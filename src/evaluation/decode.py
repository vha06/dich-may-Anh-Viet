"""Greedy Search, Beam Search (with Google NMT length penalty), and DataLoader translation."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from torch.utils.data import DataLoader, RandomSampler

from src.data.dataset import TranslationDataset
from src.data.tokenizer import (
    BOS_ID,
    DEFAULT_MAX_SEQ_LEN,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    BaseTokenizer,
)
from src.evaluation.metrics import DEFAULT_TOKENIZE, compute_corpus_bleu

_SEQ2SEQ_CLS: type[Any] | None
try:
    from src.models.seq2seq_lstm import Seq2SeqLSTM as _Seq2SeqCls

    _SEQ2SEQ_CLS = _Seq2SeqCls
except ImportError:
    _SEQ2SEQ_CLS = None

_TRANSFORMER_CLS: type[Any] | None
try:
    from src.models.transformer import Transformer as _TransformerCls

    _TRANSFORMER_CLS = _TransformerCls
except ImportError:
    _TRANSFORMER_CLS = None

DEFAULT_BEAM_SIZE = 4
DEFAULT_LENGTH_PENALTY = 0.6


@dataclass
class DecodeResult:
    """Unified decoding output shared by Seq2Seq and future Transformer decoders.

    Attributes:
        token_ids: Generated token IDs per sentence, retaining `<eos>` at the end so
            `len(token_ids[i]) == attn_weights[i].shape[0]` matches 1-to-1.
        scores: Cumulative (or length-normalized) log-probability score per sentence.
        attn_weights: Optional per-sentence alignment tensor of shape `(L_gen_i, S_i)`
            trimmed to the exact generated and source lengths, or `None` without Attention.
    """

    token_ids: list[list[int]]
    scores: list[float]
    attn_weights: list[torch.Tensor] | None


def _length_penalty_denom(length: int, alpha: float) -> float:
    """Google NMT length normalization denominator ((5 + |Y|) / 6)^alpha (Wu et al., 2016)."""
    if alpha == 0.0:
        return 1.0
    return float(((5.0 + max(length, 1)) / 6.0) ** alpha)


def _resolve_special_ids(
    model: Any,
    pad_id: int | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
    unk_id: int | None = None,
) -> tuple[int, int, int, int]:
    """Resolve (pad_id, bos_id, eos_id, unk_id) from explicit args, model attrs, or defaults."""
    resolved_pad = pad_id if pad_id is not None else getattr(model, "pad_id", PAD_ID)
    resolved_bos = bos_id if bos_id is not None else getattr(model, "bos_id", BOS_ID)
    resolved_eos = eos_id if eos_id is not None else getattr(model, "eos_id", EOS_ID)
    resolved_unk = unk_id if unk_id is not None else getattr(model, "unk_id", UNK_ID)
    return int(resolved_pad), int(resolved_bos), int(resolved_eos), int(resolved_unk)


def _is_hung_seq2seq(model: Any) -> bool:
    """Detect Hưng's Seq2SeqLSTM variant (pad=True src_mask and 5-tuple input-feeding decoder)."""
    decoder = getattr(model, "decoder", None)
    if decoder is None:
        return False
    if hasattr(decoder, "input_feeding"):
        return True
    try:
        params = set(inspect.signature(decoder.forward).parameters.keys())
    except (TypeError, ValueError):
        return False
    return ("attn_hidden" in params) or ("cell" in params)


def _mask_invalid_decode_logits(
    logits: torch.Tensor,
    pad_id: int,
    bos_id: int,
    unk_id: int | None = None,
    suppress_unk: bool = False,
) -> torch.Tensor:
    """Mask <pad>, <bos>, and optionally <unk> logits to -inf before log_softmax during decoding."""
    masked = logits.clone()
    masked[..., pad_id] = float("-inf")
    masked[..., bos_id] = float("-inf")
    if suppress_unk and unk_id is not None:
        masked[..., unk_id] = float("-inf")
    return masked


def greedy_decode_seq2seq(
    model: Any,
    src_ids: torch.Tensor,
    src_lengths: torch.Tensor | None = None,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    length_penalty: float = 0.0,
    *,
    suppress_unk: bool = False,
    pad_id: int | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
    unk_id: int | None = None,
) -> DecodeResult:
    """Decode a Seq2Seq batch in parallel with Greedy Search while preserving train/eval mode."""
    if max_len < 1:
        raise ValueError(f"max_len phai >= 1, nhan {max_len}")
    if length_penalty < 0.0:
        raise ValueError(f"length_penalty phai >= 0.0, nhan {length_penalty}")

    resolved_pad_id, resolved_bos_id, resolved_eos_id, resolved_unk_id = _resolve_special_ids(
        model, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id, unk_id=unk_id
    )
    resolved_src_lengths = _resolve_src_lengths(
        src_ids, src_lengths, pad_id=resolved_pad_id
    )
    is_hung = _is_hung_seq2seq(model)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            batch_size = src_ids.size(0)
            device = src_ids.device

            if is_hung:
                src_mask_pad = src_ids == resolved_pad_id
                encoder_outputs, (h_state, c_state) = model.encoder(src_ids, src_mask_pad)
                attn_hidden: torch.Tensor | None = None
            else:
                src_mask_valid = src_ids != resolved_pad_id
                encoder_outputs, hidden = model.encoder(src_ids, resolved_src_lengths)

            input_token = torch.full(
                (batch_size,), resolved_bos_id, dtype=torch.long, device=device
            )
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
            cum_log_probs = torch.zeros(batch_size, dtype=torch.float32, device=device)

            step_tokens: list[torch.Tensor] = []
            step_attns: list[torch.Tensor] = []

            for _ in range(max_len):
                if is_hung:
                    logits_t, h_state, c_state, attn_t, attn_hidden = model.decoder(
                        input_token,
                        h_state.contiguous(),
                        c_state.contiguous(),
                        encoder_outputs,
                        src_mask_pad,
                        attn_hidden,
                    )
                    logits_t = logits_t.float()
                else:
                    logits_t, hidden, attn_t = model.decoder(
                        input_token,
                        hidden,
                        encoder_outputs=encoder_outputs,
                        src_mask=src_mask_valid,
                    )

                masked_logits = _mask_invalid_decode_logits(
                    logits_t,
                    resolved_pad_id,
                    resolved_bos_id,
                    unk_id=resolved_unk_id,
                    suppress_unk=suppress_unk,
                )
                log_probs = torch.log_softmax(masked_logits, dim=-1)
                top_logp, raw_next = log_probs.max(dim=-1)

                cum_log_probs = cum_log_probs + torch.where(
                    finished, torch.zeros_like(top_logp), top_logp
                )
                next_token = raw_next.masked_fill(finished, resolved_pad_id)
                step_tokens.append(next_token)
                if attn_t is not None:
                    step_attns.append(attn_t)

                finished = finished | (next_token == resolved_eos_id)
                if finished.all():
                    break
                input_token = next_token

            token_ids_list: list[list[int]] = []
            scores_list: list[float] = []
            attn_list: list[torch.Tensor] | None = [] if step_attns else None

            for i in range(batch_size):
                raw_seq = [int(t[i].item()) for t in step_tokens]
                if resolved_eos_id in raw_seq:
                    l_gen = raw_seq.index(resolved_eos_id) + 1
                else:
                    l_gen = len(raw_seq)

                token_ids_list.append(raw_seq[:l_gen])
                scores_list.append(
                    float(cum_log_probs[i].item())
                    / _length_penalty_denom(l_gen, length_penalty)
                )
                if attn_list is not None:
                    s_len_i = int(resolved_src_lengths[i].item())
                    per_sent_attn = torch.stack(
                        [a[i, :s_len_i].float() for a in step_attns[:l_gen]], dim=0
                    )
                    attn_list.append(per_sent_attn.detach().cpu())

            return DecodeResult(
                token_ids=token_ids_list,
                scores=scores_list,
                attn_weights=attn_list,
            )
    finally:
        model.train(was_training)


def beam_search_seq2seq(
    model: Any,
    src_ids: torch.Tensor,
    src_lengths: torch.Tensor | None = None,
    beam_size: int = DEFAULT_BEAM_SIZE,
    length_penalty: float = DEFAULT_LENGTH_PENALTY,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    *,
    suppress_unk: bool = False,
    pad_id: int | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
    unk_id: int | None = None,
) -> DecodeResult:
    """Decode a Seq2Seq batch using batched Encoder + per-sentence Beam Search with length penalty."""
    if beam_size < 1:
        raise ValueError(f"beam_size phai >= 1, nhan {beam_size}")
    if length_penalty < 0.0:
        raise ValueError(f"length_penalty phai >= 0.0, nhan {length_penalty}")
    if max_len < 1:
        raise ValueError(f"max_len phai >= 1, nhan {max_len}")

    resolved_pad_id, resolved_bos_id, resolved_eos_id, resolved_unk_id = _resolve_special_ids(
        model, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id, unk_id=unk_id
    )
    resolved_src_lengths = _resolve_src_lengths(
        src_ids, src_lengths, pad_id=resolved_pad_id
    )
    is_hung = _is_hung_seq2seq(model)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            batch_size = src_ids.size(0)
            device = src_ids.device

            if is_hung:
                encoder_outputs, (h_enc, c_enc) = model.encoder(
                    src_ids, src_ids == resolved_pad_id
                )
            else:
                encoder_outputs, (h_enc, c_enc) = model.encoder(
                    src_ids, resolved_src_lengths
                )

            token_ids_list: list[list[int]] = []
            scores_list: list[float] = []
            attn_results: list[torch.Tensor] = []
            has_attention = True

            for i in range(batch_size):
                s_len_i = int(resolved_src_lengths[i].item())
                enc_out_i = encoder_outputs[i : i + 1, :s_len_i, :]
                src_mask_i = (
                    torch.zeros((1, s_len_i), dtype=torch.bool, device=device)
                    if is_hung
                    else torch.ones((1, s_len_i), dtype=torch.bool, device=device)
                )

                h_active = h_enc[:, i : i + 1, :].contiguous()
                c_active = c_enc[:, i : i + 1, :].contiguous()
                attn_hidden_active: torch.Tensor | None = None
                input_tokens = torch.tensor(
                    [resolved_bos_id], dtype=torch.long, device=device
                )
                beam_scores = torch.zeros(1, dtype=torch.float32, device=device)
                beam_seqs: list[list[int]] = [[]]
                beam_attns: list[list[torch.Tensor]] = [[]]

                completed: list[tuple[float, list[int], list[torch.Tensor]]] = []
                remaining_beams = beam_size

                for _ in range(max_len):
                    num_active = input_tokens.size(0)
                    if is_hung:
                        logits_t, h_next, c_next, attn_t, attn_hidden_next = model.decoder(
                            input_tokens,
                            h_active.contiguous(),
                            c_active.contiguous(),
                            enc_out_i.expand(num_active, -1, -1),
                            src_mask_i.expand(num_active, -1),
                            attn_hidden_active,
                        )
                        logits_t = logits_t.float()
                    else:
                        logits_t, (h_next, c_next), attn_t = model.decoder(
                            input_tokens,
                            (h_active, c_active),
                            encoder_outputs=enc_out_i.expand(num_active, -1, -1),
                            src_mask=src_mask_i.expand(num_active, -1),
                        )
                        attn_hidden_next = None

                    if attn_t is None:
                        has_attention = False

                    masked_logits = _mask_invalid_decode_logits(
                        logits_t,
                        resolved_pad_id,
                        resolved_bos_id,
                        unk_id=resolved_unk_id,
                        suppress_unk=suppress_unk,
                    )
                    log_probs = torch.log_softmax(masked_logits, dim=-1)
                    vocab_size = log_probs.size(-1)

                    total_scores = beam_scores.unsqueeze(1) + log_probs
                    flat_scores = total_scores.reshape(-1)
                    k_cand = min(remaining_beams, flat_scores.numel())
                    top_scores, top_indices = torch.topk(flat_scores, k=k_cand)

                    next_parents: list[int] = []
                    next_tokens: list[int] = []
                    next_scores: list[float] = []
                    next_seqs: list[list[int]] = []
                    next_attns: list[list[torch.Tensor]] = []

                    for cand_score, flat_idx in zip(top_scores, top_indices):
                        flat_val = int(flat_idx.item())
                        p_idx = flat_val // vocab_size
                        tok_id = flat_val % vocab_size
                        score_val = float(cand_score.item())

                        seq = beam_seqs[p_idx] + [tok_id]
                        attn_hist = (
                            beam_attns[p_idx] + [attn_t[p_idx].float().detach().cpu()]
                            if attn_t is not None
                            else []
                        )

                        if tok_id == resolved_eos_id:
                            norm_score = score_val / _length_penalty_denom(
                                len(seq), length_penalty
                            )
                            completed.append((norm_score, seq, attn_hist))
                            remaining_beams -= 1
                        else:
                            next_parents.append(p_idx)
                            next_tokens.append(tok_id)
                            next_scores.append(score_val)
                            next_seqs.append(seq)
                            next_attns.append(attn_hist)

                    if remaining_beams <= 0 or not next_tokens:
                        break

                    parent_tensor = torch.tensor(
                        next_parents, dtype=torch.long, device=device
                    )
                    input_tokens = torch.tensor(
                        next_tokens, dtype=torch.long, device=device
                    )
                    beam_scores = torch.tensor(
                        next_scores, dtype=torch.float32, device=device
                    )
                    h_active = h_next.index_select(1, parent_tensor).contiguous()
                    c_active = c_next.index_select(1, parent_tensor).contiguous()
                    if is_hung and attn_hidden_next is not None:
                        attn_hidden_active = attn_hidden_next.index_select(
                            0, parent_tensor
                        ).contiguous()
                    beam_seqs = next_seqs
                    beam_attns = next_attns

                if completed:
                    best_score, best_seq, best_attn = max(
                        completed, key=lambda item: item[0]
                    )
                else:
                    best_idx = max(
                        range(len(beam_seqs)),
                        key=lambda idx: float(beam_scores[idx].item())
                        / _length_penalty_denom(len(beam_seqs[idx]), length_penalty),
                    )
                    best_seq = beam_seqs[best_idx]
                    best_score = float(beam_scores[best_idx].item()) / _length_penalty_denom(
                        len(best_seq), length_penalty
                    )
                    best_attn = beam_attns[best_idx]

                token_ids_list.append(best_seq)
                scores_list.append(best_score)
                if has_attention and best_attn:
                    attn_results.append(torch.stack(best_attn, dim=0))

            return DecodeResult(
                token_ids=token_ids_list,
                scores=scores_list,
                attn_weights=attn_results if has_attention and attn_results else None,
            )
    finally:
        model.train(was_training)


def _is_transformer_model(model: Any) -> bool:
    """Detect Transformer models cleanly via class check or encode/decode duck-typing."""
    if _TRANSFORMER_CLS is not None and isinstance(model, _TRANSFORMER_CLS):
        return True
    if _SEQ2SEQ_CLS is not None and isinstance(model, _SEQ2SEQ_CLS):
        return False
    return callable(getattr(model, "encode", None)) and callable(
        getattr(model, "decode", None)
    )


def _resolve_src_lengths(
    src_ids: torch.Tensor,
    src_lengths: torch.Tensor | None,
    pad_id: int,
) -> torch.Tensor:
    if src_ids.ndim != 2 or src_ids.size(0) == 0 or src_ids.size(1) == 0:
        raise ValueError(
            f"src_ids phai la tensor 2D (B > 0, S > 0), nhan shape {tuple(src_ids.shape)}"
        )
    if src_lengths is None:
        return (src_ids != pad_id).sum(dim=1).clamp(min=1)
    if src_lengths.ndim != 1 or src_lengths.size(0) != src_ids.size(0):
        raise ValueError(
            f"src_lengths phai la tensor 1D khop batch size={src_ids.size(0)}, nhan {tuple(src_lengths.shape)}"
        )
    return src_lengths


def _validate_transformer_decode_args(
    model: Any,
    max_len: int,
    length_penalty: float,
    beam_size: int | None = None,
) -> None:
    if beam_size is not None and beam_size < 1:
        raise ValueError(f"beam_size phai >= 1, nhan {beam_size}")
    if length_penalty < 0.0:
        raise ValueError(f"length_penalty phai >= 0.0, nhan {length_penalty}")
    if max_len < 1:
        raise ValueError(f"max_len phai >= 1, nhan {max_len}")
    model_max_len = getattr(model, "max_len", None)
    if isinstance(model_max_len, int) and not isinstance(model_max_len, bool):
        if max_len > model_max_len:
            raise ValueError(
                f"max_len ({max_len}) vuot qua gioi han Positional Encoding cua model ({model_max_len})"
            )


def greedy_decode_transformer(
    model: Any,
    src_ids: torch.Tensor,
    src_lengths: torch.Tensor | None = None,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    length_penalty: float = 0.0,
    *,
    suppress_unk: bool = False,
    unk_id: int | None = None,
) -> DecodeResult:
    """Autoregressively decode a Transformer batch with Greedy Search."""
    _validate_transformer_decode_args(model, max_len=max_len, length_penalty=length_penalty)
    resolved_pad_id, resolved_bos_id, resolved_eos_id, resolved_unk_id = _resolve_special_ids(
        model, unk_id=unk_id
    )
    resolved_src_lengths = _resolve_src_lengths(
        src_ids, src_lengths, pad_id=resolved_pad_id
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            batch_size = src_ids.size(0)
            device = src_ids.device
            enc_output, src_mask = model.encode(src_ids)

            generated = torch.full(
                (batch_size, 1), resolved_bos_id, dtype=torch.long, device=device
            )
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
            cum_log_probs = torch.zeros(batch_size, dtype=torch.float32, device=device)

            step_tokens: list[torch.Tensor] = []
            step_attns: list[torch.Tensor] = []

            for step in range(max_len):
                logits, cross_attn = model.decode(
                    generated, enc_output, src_mask=src_mask
                )
                logits_t = logits[:, -1, :].float()
                masked_logits = _mask_invalid_decode_logits(
                    logits_t,
                    resolved_pad_id,
                    resolved_bos_id,
                    unk_id=resolved_unk_id,
                    suppress_unk=suppress_unk,
                )
                log_probs = torch.log_softmax(masked_logits, dim=-1)
                top_logp, raw_next = log_probs.max(dim=-1)

                # Finished sentences wait for longer ones without accumulating extra log_probs
                cum_log_probs = cum_log_probs + torch.where(
                    finished, torch.zeros_like(top_logp), top_logp
                )
                next_token = raw_next.masked_fill(finished, resolved_pad_id)
                step_tokens.append(next_token)
                if cross_attn is not None:
                    step_attns.append(cross_attn[:, :, -1, :].float().mean(dim=1))

                finished = finished | (next_token == resolved_eos_id)
                if finished.all():
                    break
                # Avoid calling model.decode with T = max_len + 1 on step = max_len - 1
                if step + 1 < max_len:
                    generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            token_ids_list: list[list[int]] = []
            scores_list: list[float] = []
            attn_list: list[torch.Tensor] | None = [] if step_attns else None

            for i in range(batch_size):
                raw_seq = [int(t[i].item()) for t in step_tokens]
                if resolved_eos_id in raw_seq:
                    l_gen = raw_seq.index(resolved_eos_id) + 1
                else:
                    l_gen = len(raw_seq)

                token_ids_list.append(raw_seq[:l_gen])
                scores_list.append(
                    float(cum_log_probs[i].item())
                    / _length_penalty_denom(l_gen, length_penalty)
                )
                if attn_list is not None:
                    s_len_i = int(resolved_src_lengths[i].item())
                    per_sent_attn = torch.stack(
                        [a[i, :s_len_i] for a in step_attns[:l_gen]], dim=0
                    )
                    attn_list.append(per_sent_attn.detach().cpu())

            return DecodeResult(
                token_ids=token_ids_list,
                scores=scores_list,
                attn_weights=attn_list,
            )
    finally:
        model.train(was_training)


def beam_search_transformer(
    model: Any,
    src_ids: torch.Tensor,
    src_lengths: torch.Tensor | None = None,
    beam_size: int = DEFAULT_BEAM_SIZE,
    length_penalty: float = DEFAULT_LENGTH_PENALTY,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    *,
    suppress_unk: bool = False,
    unk_id: int | None = None,
) -> DecodeResult:
    """Decode a Transformer batch using batched Encoder + per-sentence Beam Search."""
    _validate_transformer_decode_args(
        model, max_len=max_len, length_penalty=length_penalty, beam_size=beam_size
    )
    resolved_pad_id, resolved_bos_id, resolved_eos_id, resolved_unk_id = _resolve_special_ids(
        model, unk_id=unk_id
    )
    resolved_src_lengths = _resolve_src_lengths(
        src_ids, src_lengths, pad_id=resolved_pad_id
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            batch_size = src_ids.size(0)
            device = src_ids.device
            enc_output, src_mask = model.encode(src_ids)

            token_ids_list: list[list[int]] = []
            scores_list: list[float] = []
            attn_results: list[torch.Tensor] = []
            has_attention = True

            for i in range(batch_size):
                s_len_i = int(resolved_src_lengths[i].item())
                enc_out_i = enc_output[i : i + 1, :s_len_i, :]
                src_mask_i = src_mask[i : i + 1, :, :, :s_len_i]

                beam_tokens = torch.tensor(
                    [[resolved_bos_id]], dtype=torch.long, device=device
                )
                beam_scores = torch.zeros(1, dtype=torch.float32, device=device)
                beam_seqs: list[list[int]] = [[]]
                beam_attns: list[list[torch.Tensor]] = [[]]

                completed: list[tuple[float, list[int], list[torch.Tensor]]] = []
                remaining_beams = beam_size

                for step in range(max_len):
                    num_active = beam_tokens.size(0)
                    logits, cross_attn = model.decode(
                        beam_tokens,
                        enc_out_i.expand(num_active, -1, -1),
                        src_mask=src_mask_i.expand(num_active, -1, -1, -1),
                    )
                    attn_t = (
                        cross_attn[:, :, -1, :].float().mean(dim=1)
                        if cross_attn is not None
                        else None
                    )
                    if attn_t is None:
                        has_attention = False

                    logits_t = logits[:, -1, :].float()
                    masked_logits = _mask_invalid_decode_logits(
                        logits_t,
                        resolved_pad_id,
                        resolved_bos_id,
                        unk_id=resolved_unk_id,
                        suppress_unk=suppress_unk,
                    )
                    log_probs = torch.log_softmax(masked_logits, dim=-1)
                    vocab_size = log_probs.size(-1)

                    total_scores = beam_scores.unsqueeze(1) + log_probs
                    flat_scores = total_scores.reshape(-1)
                    k_cand = min(remaining_beams, flat_scores.numel())
                    top_scores, top_indices = torch.topk(flat_scores, k=k_cand)

                    next_parents: list[int] = []
                    next_tokens: list[int] = []
                    next_scores: list[float] = []
                    next_seqs: list[list[int]] = []
                    next_attns: list[list[torch.Tensor]] = []

                    for cand_score, flat_idx in zip(top_scores, top_indices):
                        flat_val = int(flat_idx.item())
                        p_idx = flat_val // vocab_size
                        tok_id = flat_val % vocab_size
                        score_val = float(cand_score.item())

                        seq = beam_seqs[p_idx] + [tok_id]
                        attn_hist = (
                            beam_attns[p_idx] + [attn_t[p_idx].detach().cpu()]
                            if attn_t is not None
                            else []
                        )

                        if tok_id == resolved_eos_id:
                            norm_score = score_val / _length_penalty_denom(
                                len(seq), length_penalty
                            )
                            completed.append((norm_score, seq, attn_hist))
                            remaining_beams -= 1
                        else:
                            next_parents.append(p_idx)
                            next_tokens.append(tok_id)
                            next_scores.append(score_val)
                            next_seqs.append(seq)
                            next_attns.append(attn_hist)

                    if remaining_beams <= 0 or not next_tokens:
                        break

                    beam_scores = torch.tensor(
                        next_scores, dtype=torch.float32, device=device
                    )
                    beam_seqs = next_seqs
                    beam_attns = next_attns

                    # Do not extend beam_tokens past max_len on the final iteration
                    if step + 1 < max_len:
                        parent_tensor = torch.tensor(
                            next_parents, dtype=torch.long, device=device
                        )
                        next_tok_col = torch.tensor(
                            next_tokens, dtype=torch.long, device=device
                        ).unsqueeze(1)
                        beam_tokens = torch.cat(
                            [beam_tokens.index_select(0, parent_tensor), next_tok_col],
                            dim=1,
                        )

                if completed:
                    best_score, best_seq, best_attn = max(
                        completed, key=lambda item: item[0]
                    )
                else:
                    best_idx = max(
                        range(len(beam_seqs)),
                        key=lambda idx: float(beam_scores[idx].item())
                        / _length_penalty_denom(len(beam_seqs[idx]), length_penalty),
                    )
                    best_seq = beam_seqs[best_idx]
                    best_score = float(beam_scores[best_idx].item()) / _length_penalty_denom(
                        len(best_seq), length_penalty
                    )
                    best_attn = beam_attns[best_idx]

                token_ids_list.append(best_seq)
                scores_list.append(best_score)
                if has_attention and best_attn:
                    attn_results.append(torch.stack(best_attn, dim=0))

            return DecodeResult(
                token_ids=token_ids_list,
                scores=scores_list,
                attn_weights=attn_results if has_attention and attn_results else None,
            )
    finally:
        model.train(was_training)


def translate_dataloader(
    model: Any,
    dataloader: DataLoader,
    tgt_tokenizer: BaseTokenizer,
    strategy: str = "greedy",
    beam_size: int = DEFAULT_BEAM_SIZE,
    length_penalty: float = DEFAULT_LENGTH_PENALTY,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    device: torch.device | str | None = None,
    references: Sequence[str] | None = None,
    decode_fn: Callable[..., DecodeResult] | None = None,
    tokenize: str = DEFAULT_TOKENIZE,
    max_batches: int | None = None,
    suppress_unk: bool = False,
) -> dict[str, Any]:
    """Translate an entire DataLoader and evaluate SacreBLEU against untouched gold references."""
    if references is None:
        if not isinstance(dataloader.dataset, TranslationDataset):
            raise ValueError(
                "Can truyen danh sach references goc khi dataset khong phai TranslationDataset."
            )
        if isinstance(dataloader.sampler, RandomSampler):
            raise ValueError(
                "Khong the tu doi chieu gold references tren DataLoader dang shuffle=True."
            )

    norm_strategy = strategy.strip().lower()
    if decode_fn is None and norm_strategy not in ("greedy", "beam"):
        raise ValueError(
            f"Khong ho tro strategy={strategy!r}; chon 'greedy', 'beam', hoac truyen decode_fn."
        )

    if device is None:
        try:
            target_device = next(model.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")
    else:
        target_device = torch.device(device)

    tok_pad = getattr(tgt_tokenizer, "pad_id", PAD_ID)
    tok_bos = getattr(tgt_tokenizer, "bos_id", BOS_ID)
    tok_eos = getattr(tgt_tokenizer, "eos_id", EOS_ID)
    tok_unk = getattr(tgt_tokenizer, "unk_id", UNK_ID)

    use_transformer = _is_transformer_model(model)
    was_training = model.training
    model.eval()
    predictions: list[str] = []
    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                src_ids = batch["src_ids"].to(target_device)
                src_lengths = batch["src_lengths"].to(target_device)

                if decode_fn is not None:
                    result = decode_fn(model, src_ids, src_lengths, max_len=max_len)
                elif use_transformer:
                    if norm_strategy == "greedy":
                        result = greedy_decode_transformer(
                            model,
                            src_ids,
                            src_lengths,
                            max_len=max_len,
                            suppress_unk=suppress_unk,
                            unk_id=tok_unk,
                        )
                    else:
                        result = beam_search_transformer(
                            model,
                            src_ids,
                            src_lengths,
                            beam_size=beam_size,
                            length_penalty=length_penalty,
                            max_len=max_len,
                            suppress_unk=suppress_unk,
                            unk_id=tok_unk,
                        )
                elif norm_strategy == "greedy":
                    result = greedy_decode_seq2seq(
                        model,
                        src_ids,
                        src_lengths,
                        max_len=max_len,
                        suppress_unk=suppress_unk,
                        pad_id=tok_pad,
                        bos_id=tok_bos,
                        eos_id=tok_eos,
                        unk_id=tok_unk,
                    )
                else:
                    result = beam_search_seq2seq(
                        model,
                        src_ids,
                        src_lengths,
                        beam_size=beam_size,
                        length_penalty=length_penalty,
                        max_len=max_len,
                        suppress_unk=suppress_unk,
                        pad_id=tok_pad,
                        bos_id=tok_bos,
                        eos_id=tok_eos,
                        unk_id=tok_unk,
                    )

                for seq_ids in result.token_ids:
                    predictions.append(
                        tgt_tokenizer.decode(seq_ids, skip_special_tokens=True)
                    )
    finally:
        model.train(was_training)

    num_sentences = len(predictions)
    if references is not None:
        gold_refs = list(references)[:num_sentences]
    else:
        assert isinstance(dataloader.dataset, TranslationDataset)
        gold_refs = dataloader.dataset.tgt_lines[:num_sentences]

    metrics = compute_corpus_bleu(predictions, gold_refs, tokenize=tokenize)
    return {
        "bleu": metrics["bleu"],
        "metrics": metrics,
        "predictions": predictions,
        "references": gold_refs,
        "num_sentences": num_sentences,
        "strategy": "custom" if decode_fn is not None else norm_strategy,
        "suppress_unk": suppress_unk,
    }
