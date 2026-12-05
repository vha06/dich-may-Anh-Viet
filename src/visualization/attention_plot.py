"""Extract and plot En-Vi Attention Maps for Seq2Seq Luong Attention and Transformer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.train import build_model_from_config, load_config, resolve_device
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, BaseTokenizer, load_tokenizer
from src.evaluation.decode import (
    beam_search_seq2seq,
    beam_search_transformer,
    greedy_decode_seq2seq,
    greedy_decode_transformer,
)

SPECIAL_TOKEN_STRS = frozenset({"<pad>", "<bos>", "<eos>", "<s>", "</s>"})


@dataclass
class ModelBundle:
    """Loaded checkpoint, model, YAML config, tokenizers, and decode defaults."""

    arch: str
    experiment_name: str
    model: torch.nn.Module
    cfg: dict[str, Any]
    src_tokenizer: BaseTokenizer
    tgt_tokenizer: BaseTokenizer
    device: torch.device
    default_beam_size: int
    default_length_penalty: float
    default_max_len: int


@dataclass
class AttentionExtraction:
    """Extracted translation, subword/word tokens, attention matrices, and alignment metrics."""

    arch: str
    model_label: str
    strategy: str
    beam_size: int
    length_penalty: float
    src_text: str
    translation: str
    src_subwords: list[str]
    tgt_subwords: list[str]
    src_words: list[str]
    tgt_words: list[str]
    subword_attn: np.ndarray  # (L_sub_tgt, L_sub_src)
    word_attn: np.ndarray  # (L_w_tgt, L_w_src)
    stats_subword: dict[str, float]
    stats_word: dict[str, float]
    selected_layer: int | None = None
    selected_layer_label: str = "Luong (General)"
    # Transformer-only full tensors across layers/heads: shape (num_layers, num_heads, T, S)
    tf_all_cross_subword: np.ndarray | None = None
    tf_all_cross_word: np.ndarray | None = None
    tf_layer_stats_word: list[dict[str, float]] = field(default_factory=list)


def _strip_bpe_suffix(token: str) -> str:
    if token.endswith("</w>"):
        return token[:-4]
    if token.startswith("▁"):
        return token[1:]
    return token


def _group_subword_indices(tokens: Sequence[str]) -> list[tuple[str, list[int]]]:
    """Group Word-boundary BPE (`</w>`) or SentencePiece (`▁`) tokens into whole words."""
    if not tokens:
        return []

    uses_sp = any(t.startswith("▁") for t in tokens if t not in SPECIAL_TOKEN_STRS)
    groups: list[tuple[str, list[int]]] = []
    cur_pieces: list[str] = []
    cur_indices: list[int] = []

    if uses_sp:
        for idx, tok in enumerate(tokens):
            if tok in SPECIAL_TOKEN_STRS:
                if cur_indices:
                    groups.append(("".join(cur_pieces), cur_indices))
                    cur_pieces, cur_indices = [], []
                groups.append((tok, [idx]))
                continue
            if tok.startswith("▁"):
                if cur_indices:
                    groups.append(("".join(cur_pieces), cur_indices))
                cur_pieces = [_strip_bpe_suffix(tok)]
                cur_indices = [idx]
            else:
                cur_pieces.append(tok)
                cur_indices.append(idx)
        if cur_indices:
            groups.append(("".join(cur_pieces), cur_indices))
        return groups

    # Default HuggingFace Word-boundary BPE (`</w>`)
    for idx, tok in enumerate(tokens):
        if tok in SPECIAL_TOKEN_STRS:
            if cur_indices:
                groups.append(("".join(cur_pieces), cur_indices))
                cur_pieces, cur_indices = [], []
            groups.append((tok, [idx]))
            continue
        cur_pieces.append(_strip_bpe_suffix(tok))
        cur_indices.append(idx)
        if tok.endswith("</w>"):
            groups.append(("".join(cur_pieces), cur_indices))
            cur_pieces, cur_indices = [], []

    if cur_indices:
        groups.append(("".join(cur_pieces), cur_indices))
    return groups


def _compute_spearman_monotonicity(attn: np.ndarray) -> float:
    """Measure monotonic vs reordered diagonal trend via rank correlation of expected source idx."""
    t_len, s_len = attn.shape
    if t_len < 2 or s_len < 2:
        return 1.0
    src_positions = np.arange(s_len, dtype=np.float64)
    exp_src = (attn.astype(np.float64) * src_positions[None, :]).sum(axis=1)
    tgt_positions = np.arange(t_len, dtype=np.float64)

    # Convert to average ranks cleanly without requiring scipy
    def _rankdata(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        sorted_arr = arr[order]
        n = len(arr)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_arr[j] == sorted_arr[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            for k in range(i, j):
                ranks[order[k]] = avg_rank
            i = j
        return ranks

    rx = _rankdata(tgt_positions)
    ry = _rankdata(exp_src)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    if denom < 1e-12:
        return 0.0
    return float((dx * dy).sum() / denom)


def compute_alignment_stats(
    attn: np.ndarray,
    *,
    special_token_mass: float = 0.0,
) -> dict[str, float]:
    """Compute entropy (nats), peak focus, special-token sink mass, and monotonicity."""
    arr = np.asarray(attn, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return {
            "mean_entropy": 0.0,
            "normalized_entropy": 0.0,
            "mean_max_weight": 0.0,
            "special_token_mass": float(special_token_mass),
            "monotonicity_spearman": 0.0,
        }

    row_sums = arr.sum(axis=1, keepdims=True)
    safe_probs = np.where(row_sums > 1e-12, arr / np.maximum(row_sums, 1e-12), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(safe_probs > 1e-12, np.log(safe_probs), 0.0)
    row_entropy = -(safe_probs * log_p).sum(axis=1)
    max_ent = float(np.log(max(arr.shape[1], 1))) if arr.shape[1] > 1 else 1.0
    mean_ent = float(row_entropy.mean())
    norm_ent = float(mean_ent / max(max_ent, 1e-12)) if arr.shape[1] > 1 else 0.0
    mean_max = float(safe_probs.max(axis=1).mean())
    mono = _compute_spearman_monotonicity(safe_probs)

    return {
        "mean_entropy": round(mean_ent, 4),
        "normalized_entropy": round(norm_ent, 4),
        "mean_max_weight": round(mean_max, 4),
        "special_token_mass": round(float(special_token_mass), 4),
        "monotonicity_spearman": round(mono, 4),
    }


def aggregate_bpe_attention_to_words(
    attn_matrix: np.ndarray | torch.Tensor,
    src_tokens: Sequence[str],
    tgt_tokens: Sequence[str],
    *,
    include_special: bool = False,
) -> tuple[np.ndarray, list[str], list[str], float]:
    """Aggregate subword-level attention `(T_sub, S_sub)` to word-level `(T_word, S_word)`.

    Source subwords belonging to the same word have their weights summed (conservation of
    mass across columns), while target subwords belonging to the same output word are
    averaged (mean over rows). When `include_special=False`, `<bos>`/`<eos>`/`<pad>` tokens
    are filtered out, their absorbed probability mass is returned as `special_token_mass`,
    and remaining content rows are renormalized to sum to 1.0.
    """
    arr = (
        attn_matrix.detach().cpu().numpy().astype(np.float64)
        if isinstance(attn_matrix, torch.Tensor)
        else np.asarray(attn_matrix, dtype=np.float64)
    )
    if arr.ndim != 2:
        raise ValueError(f"attn_matrix must be 2D, got shape {arr.shape}")
    if arr.shape[0] != len(tgt_tokens) or arr.shape[1] != len(src_tokens):
        raise ValueError(
            f"Shape mismatch: attn={arr.shape} vs tgt={len(tgt_tokens)}, src={len(src_tokens)}"
        )

    src_groups = _group_subword_indices(src_tokens)
    tgt_groups = _group_subword_indices(tgt_tokens)

    # First keep full special-token info on target content rows for accurate sink measurement
    tgt_content_indices = [
        i for i, tok in enumerate(tgt_tokens) if tok not in SPECIAL_TOKEN_STRS
    ]
    src_special_indices = [
        j for j, tok in enumerate(src_tokens) if tok in SPECIAL_TOKEN_STRS
    ]
    if tgt_content_indices and src_special_indices:
        special_mass = float(
            arr[np.ix_(tgt_content_indices, src_special_indices)].sum(axis=1).mean()
        )
    else:
        special_mass = 0.0

    if not include_special:
        filtered_src = [(w, idxs) for w, idxs in src_groups if w not in SPECIAL_TOKEN_STRS]
        filtered_tgt = [(w, idxs) for w, idxs in tgt_groups if w not in SPECIAL_TOKEN_STRS]
        if filtered_src and filtered_tgt:
            src_groups, tgt_groups = filtered_src, filtered_tgt

    # Step 1: Sum columns across source subwords per source word
    col_merged = np.zeros((arr.shape[0], len(src_groups)), dtype=np.float64)
    src_words: list[str] = []
    for col_idx, (word, s_idxs) in enumerate(src_groups):
        col_merged[:, col_idx] = arr[:, s_idxs].sum(axis=1)
        src_words.append(word if include_special else _strip_bpe_suffix(word))

    # Step 2: Average rows across target subwords per target word
    word_attn = np.zeros((len(tgt_groups), len(src_groups)), dtype=np.float64)
    tgt_words: list[str] = []
    for row_idx, (word, t_idxs) in enumerate(tgt_groups):
        word_attn[row_idx, :] = col_merged[t_idxs, :].mean(axis=0)
        tgt_words.append(word if include_special else _strip_bpe_suffix(word))

    # Step 3: Re-normalize rows cleanly (important when include_special=False drops <bos>/<eos>)
    row_sums = word_attn.sum(axis=1, keepdims=True)
    word_attn = np.where(row_sums > 1e-12, word_attn / np.maximum(row_sums, 1e-12), 0.0)
    return word_attn, src_words, tgt_words, special_mass


def load_model_bundle(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    device: str = "auto",
) -> ModelBundle:
    """Load checkpoint, build model, resolve tokenizers and decode hyperparameters."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    torch_device = resolve_device(device)
    payload = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    cfg = load_config(config_path) if config_path is not None else payload["config"]

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    dec_cfg = cfg.get("decoding", {})
    exp_cfg = cfg.get("experiment", {})

    tok_type = str(data_cfg.get("tokenizer_type", "bpe"))
    if "src_tokenizer" in data_cfg and "tgt_tokenizer" in data_cfg:
        src_tok_path = Path(data_cfg["src_tokenizer"])
        tgt_tok_path = Path(data_cfg["tgt_tokenizer"])
    else:
        tok_dir = Path(data_cfg["tokenizer_dir"])
        src_tok_path = tok_dir / f"{tok_type}_en.json"
        tgt_tok_path = tok_dir / f"{tok_type}_vi.json"

    src_tok = load_tokenizer(src_tok_path, tokenizer_type=tok_type)
    tgt_tok = load_tokenizer(tgt_tok_path, tokenizer_type=tok_type)

    model = build_model_from_config(cfg).to(torch_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    arch = str(model_cfg.get("arch", model_cfg.get("type", "seq2seq_lstm"))).strip().lower()
    exp_name = str(exp_cfg.get("name", ckpt_path.parent.name))
    default_beam = int(train_cfg.get("test_beam_size", dec_cfg.get("beam_size", 4)))
    default_lp = float(
        train_cfg.get("test_length_penalty", dec_cfg.get("length_penalty", 0.6))
    )
    default_max_len = int(dec_cfg.get("max_len", data_cfg.get("max_len", DEFAULT_MAX_SEQ_LEN)))

    return ModelBundle(
        arch=arch,
        experiment_name=exp_name,
        model=model,
        cfg=cfg,
        src_tokenizer=src_tok,
        tgt_tokenizer=tgt_tok,
        device=torch_device,
        default_beam_size=default_beam,
        default_length_penalty=default_lp,
        default_max_len=default_max_len,
    )


def _decode_id_tokens(tokenizer: BaseTokenizer, token_ids: Sequence[int]) -> list[str]:
    return [tokenizer.id_to_token(int(tid)) for tid in token_ids]


def extract_seq2seq_attention(
    bundle: ModelBundle,
    src_text: str,
    *,
    strategy: str = "beam",
    beam_size: int | None = None,
    length_penalty: float | None = None,
    max_len: int | None = None,
    include_special: bool = False,
) -> AttentionExtraction:
    """Decode one source sentence with Seq2Seq+Attention and extract its alignment matrix."""
    k = beam_size if beam_size is not None else bundle.default_beam_size
    lp = length_penalty if length_penalty is not None else bundle.default_length_penalty
    resolved_max = max_len if max_len is not None else bundle.default_max_len

    src_ids_list = bundle.src_tokenizer.encode(
        src_text, add_special_tokens=True, max_len=resolved_max
    )
    src_tensor = torch.tensor([src_ids_list], dtype=torch.long, device=bundle.device)
    src_lengths = torch.tensor([len(src_ids_list)], dtype=torch.long, device=bundle.device)

    if strategy == "greedy":
        res = greedy_decode_seq2seq(
            bundle.model,
            src_tensor,
            src_lengths,
            max_len=resolved_max,
            pad_id=bundle.tgt_tokenizer.pad_id,
            bos_id=bundle.tgt_tokenizer.bos_id,
            eos_id=bundle.tgt_tokenizer.eos_id,
            unk_id=bundle.tgt_tokenizer.unk_id,
        )
        used_k, used_lp = 1, 0.0
    else:
        res = beam_search_seq2seq(
            bundle.model,
            src_tensor,
            src_lengths,
            beam_size=k,
            length_penalty=lp,
            max_len=resolved_max,
            pad_id=bundle.tgt_tokenizer.pad_id,
            bos_id=bundle.tgt_tokenizer.bos_id,
            eos_id=bundle.tgt_tokenizer.eos_id,
            unk_id=bundle.tgt_tokenizer.unk_id,
        )
        used_k, used_lp = k, lp

    if not res.attn_weights:
        raise RuntimeError("Seq2Seq model did not return attention weights.")

    gen_ids = res.token_ids[0]
    attn_sub = res.attn_weights[0].detach().cpu().numpy().astype(np.float64)
    src_sub = _decode_id_tokens(bundle.src_tokenizer, src_ids_list)
    tgt_sub = _decode_id_tokens(bundle.tgt_tokenizer, gen_ids)

    word_attn, src_words, tgt_words, special_mass_word = aggregate_bpe_attention_to_words(
        attn_sub, src_sub, tgt_sub, include_special=include_special
    )

    # Also filter/display subword level respecting include_special
    if include_special:
        disp_sub_attn = attn_sub
        disp_src_sub = [_strip_bpe_suffix(t) for t in src_sub]
        disp_tgt_sub = [_strip_bpe_suffix(t) for t in tgt_sub]
        special_mass_sub = 0.0
    else:
        s_keep = [j for j, t in enumerate(src_sub) if t not in SPECIAL_TOKEN_STRS]
        t_keep = [i for i, t in enumerate(tgt_sub) if t not in SPECIAL_TOKEN_STRS]
        s_spec = [j for j, t in enumerate(src_sub) if t in SPECIAL_TOKEN_STRS]
        special_mass_sub = (
            float(attn_sub[np.ix_(t_keep, s_spec)].sum(axis=1).mean())
            if t_keep and s_spec
            else 0.0
        )
        sub_filtered = attn_sub[np.ix_(t_keep, s_keep)] if t_keep and s_keep else attn_sub
        rsum = sub_filtered.sum(axis=1, keepdims=True)
        disp_sub_attn = np.where(rsum > 1e-12, sub_filtered / np.maximum(rsum, 1e-12), 0.0)
        disp_src_sub = [_strip_bpe_suffix(src_sub[j]) for j in s_keep]
        disp_tgt_sub = [_strip_bpe_suffix(tgt_sub[i]) for i in t_keep]

    translation = bundle.tgt_tokenizer.decode(gen_ids, skip_special_tokens=True)
    return AttentionExtraction(
        arch="seq2seq_lstm",
        model_label="Seq2Seq Bi-LSTM (Luong)",
        strategy=strategy,
        beam_size=used_k,
        length_penalty=used_lp,
        src_text=src_text,
        translation=translation,
        src_subwords=disp_src_sub,
        tgt_subwords=disp_tgt_sub,
        src_words=src_words,
        tgt_words=tgt_words,
        subword_attn=disp_sub_attn,
        word_attn=word_attn,
        stats_subword=compute_alignment_stats(disp_sub_attn, special_token_mass=special_mass_sub),
        stats_word=compute_alignment_stats(word_attn, special_token_mass=special_mass_word),
        selected_layer=None,
        selected_layer_label="Luong (General)",
    )


def _resolve_tf_layer_matrix(
    layer_head_word: np.ndarray,
    layer_stats: list[dict[str, float]],
    tf_layer: str | int,
) -> tuple[np.ndarray, int | None, str]:
    """Select which decoder layer (or average) represents the primary cross-attention map."""
    num_layers = layer_head_word.shape[0]
    layer_mean_mats = layer_head_word.mean(axis=1)  # (num_layers, T_w, S_w)

    if isinstance(tf_layer, int) or (isinstance(tf_layer, str) and tf_layer.isdigit()):
        idx = int(tf_layer)
        if not (0 <= idx < num_layers):
            raise ValueError(f"tf_layer={idx} out of range [0, {num_layers - 1}]")
        return layer_mean_mats[idx], idx, f"Decoder Layer {idx + 1} (Head-Avg)"

    norm = str(tf_layer).strip().lower()
    if norm == "last":
        idx = num_layers - 1
        return layer_mean_mats[idx], idx, f"Decoder Layer {idx + 1} (Last, Head-Avg)"
    if norm == "all":
        return layer_mean_mats.mean(axis=0), None, f"All {num_layers} Layers (Mean)"
    if norm == "top2":
        start = max(0, num_layers - 2)
        return layer_mean_mats[start:].mean(axis=0), None, f"Decoder Layers {start + 1}-{num_layers} (Mean)"
    if norm == "best":
        # Choose the decoder layer with lowest cross-attention entropy (sharpest alignment).
        best_idx = min(range(num_layers), key=lambda i: layer_stats[i]["mean_entropy"])
        return layer_mean_mats[best_idx], best_idx, f"Decoder Layer {best_idx + 1} (Sharpest, Head-Avg)"

    raise ValueError(
        f"Unsupported tf_layer={tf_layer!r}; expected 'best', 'last', 'top2', 'all', or integer index."
    )


def extract_transformer_attention(
    bundle: ModelBundle,
    src_text: str,
    *,
    strategy: str = "beam",
    beam_size: int | None = None,
    length_penalty: float | None = None,
    max_len: int | None = None,
    tf_layer: str | int = "best",
    include_special: bool = False,
) -> AttentionExtraction:
    """Decode one source sentence with Transformer and extract all-layer/head cross-attention."""
    k = beam_size if beam_size is not None else bundle.default_beam_size
    lp = length_penalty if length_penalty is not None else bundle.default_length_penalty
    resolved_max = max_len if max_len is not None else bundle.default_max_len

    src_ids_list = bundle.src_tokenizer.encode(
        src_text, add_special_tokens=True, max_len=resolved_max
    )
    src_tensor = torch.tensor([src_ids_list], dtype=torch.long, device=bundle.device)
    src_lengths = torch.tensor([len(src_ids_list)], dtype=torch.long, device=bundle.device)

    if strategy == "greedy":
        res = greedy_decode_transformer(
            bundle.model,
            src_tensor,
            src_lengths,
            max_len=resolved_max,
            unk_id=bundle.tgt_tokenizer.unk_id,
        )
        used_k, used_lp = 1, 0.0
    else:
        res = beam_search_transformer(
            bundle.model,
            src_tensor,
            src_lengths,
            beam_size=k,
            length_penalty=lp,
            max_len=resolved_max,
            unk_id=bundle.tgt_tokenizer.unk_id,
        )
        used_k, used_lp = k, lp

    gen_ids = res.token_ids[0]
    if not gen_ids:
        raise RuntimeError("Transformer produced an empty token sequence.")

    # Replay generated sequence in 1 causal forward pass with store_attn=True to capture
    # exact cross-attention matrices for ALL layers and ALL heads.
    tgt_in_ids = [bundle.tgt_tokenizer.bos_id] + gen_ids[:-1]
    tgt_in_tensor = torch.tensor([tgt_in_ids], dtype=torch.long, device=bundle.device)
    with torch.no_grad():
        bundle.model(src_tensor, tgt_in_tensor, store_attn=True)
    attn_maps = bundle.model.get_attention_maps()
    cross_list = attn_maps.get("decoder_cross", [])
    if not cross_list or any(layer_w is None for layer_w in cross_list):
        raise RuntimeError("Transformer did not store decoder_cross attention maps.")

    # Stack -> (num_layers, num_heads, T_sub, S_sub)
    all_cross_sub = (
        torch.stack([w[0] for w in cross_list], dim=0).float().detach().cpu().numpy()
    )

    src_sub = _decode_id_tokens(bundle.src_tokenizer, src_ids_list)
    tgt_sub = _decode_id_tokens(bundle.tgt_tokenizer, gen_ids)

    num_layers, num_heads, _, _ = all_cross_sub.shape
    sample_w, src_words, tgt_words, _ = aggregate_bpe_attention_to_words(
        all_cross_sub[0, 0], src_sub, tgt_sub, include_special=include_special
    )
    all_cross_word = np.zeros(
        (num_layers, num_heads, sample_w.shape[0], sample_w.shape[1]), dtype=np.float64
    )
    layer_special_masses: list[float] = []

    for l_idx in range(num_layers):
        head_specials: list[float] = []
        for h_idx in range(num_heads):
            w_mat, _, _, sp_mass = aggregate_bpe_attention_to_words(
                all_cross_sub[l_idx, h_idx],
                src_sub,
                tgt_sub,
                include_special=include_special,
            )
            all_cross_word[l_idx, h_idx] = w_mat
            head_specials.append(sp_mass)
        layer_special_masses.append(float(np.mean(head_specials)))

    # Filter subword tensor identically if include_special=False
    if include_special:
        disp_all_sub = all_cross_sub
        disp_src_sub = [_strip_bpe_suffix(t) for t in src_sub]
        disp_tgt_sub = [_strip_bpe_suffix(t) for t in tgt_sub]
        sub_special_masses = [0.0] * num_layers
    else:
        s_keep = [j for j, t in enumerate(src_sub) if t not in SPECIAL_TOKEN_STRS]
        t_keep = [i for i, t in enumerate(tgt_sub) if t not in SPECIAL_TOKEN_STRS]
        s_spec = [j for j, t in enumerate(src_sub) if t in SPECIAL_TOKEN_STRS]
        disp_all_sub = (
            all_cross_sub[:, :, t_keep, :][:, :, :, s_keep]
            if (t_keep and s_keep)
            else all_cross_sub
        )
        rsum = disp_all_sub.sum(axis=-1, keepdims=True)
        disp_all_sub = np.where(rsum > 1e-12, disp_all_sub / np.maximum(rsum, 1e-12), 0.0)
        disp_src_sub = [_strip_bpe_suffix(src_sub[j]) for j in s_keep]
        disp_tgt_sub = [_strip_bpe_suffix(tgt_sub[i]) for i in t_keep]
        sub_special_masses = []
        for l_idx in range(num_layers):
            if t_keep and s_spec:
                sp = float(all_cross_sub[l_idx][:, t_keep, :][:, :, s_spec].sum(axis=-1).mean())
            else:
                sp = 0.0
            sub_special_masses.append(sp)

    layer_stats_word = [
        compute_alignment_stats(
            all_cross_word[l_idx].mean(axis=0),
            special_token_mass=layer_special_masses[l_idx],
        )
        for l_idx in range(num_layers)
    ]

    primary_word, sel_idx, sel_label = _resolve_tf_layer_matrix(
        all_cross_word, layer_stats_word, tf_layer
    )
    if sel_idx is not None:
        primary_sub = disp_all_sub[sel_idx].mean(axis=0)
        primary_sp_sub = sub_special_masses[sel_idx]
        primary_sp_word = layer_special_masses[sel_idx]
    elif str(tf_layer).strip().lower() == "top2":
        start = max(0, num_layers - 2)
        primary_sub = disp_all_sub[start:].mean(axis=(0, 1))
        primary_sp_sub = float(np.mean(sub_special_masses[start:]))
        primary_sp_word = float(np.mean(layer_special_masses[start:]))
    else:
        primary_sub = disp_all_sub.mean(axis=(0, 1))
        primary_sp_sub = float(np.mean(sub_special_masses))
        primary_sp_word = float(np.mean(layer_special_masses))

    translation = bundle.tgt_tokenizer.decode(gen_ids, skip_special_tokens=True)
    return AttentionExtraction(
        arch="transformer",
        model_label="Transformer Pre-LN",
        strategy=strategy,
        beam_size=used_k,
        length_penalty=used_lp,
        src_text=src_text,
        translation=translation,
        src_subwords=disp_src_sub,
        tgt_subwords=disp_tgt_sub,
        src_words=src_words,
        tgt_words=tgt_words,
        subword_attn=primary_sub,
        word_attn=primary_word,
        stats_subword=compute_alignment_stats(primary_sub, special_token_mass=primary_sp_sub),
        stats_word=compute_alignment_stats(primary_word, special_token_mass=primary_sp_word),
        selected_layer=sel_idx,
        selected_layer_label=sel_label,
        tf_all_cross_subword=disp_all_sub,
        tf_all_cross_word=all_cross_word,
        tf_layer_stats_word=layer_stats_word,
    )


def _setup_matplotlib_fonts() -> None:
    """Configure clean sans-serif font with full Vietnamese diacritic support."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.unicode_minus": False,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _draw_single_heatmap_on_ax(
    ax: plt.Axes,
    matrix: np.ndarray,
    src_tokens: Sequence[str],
    tgt_tokens: Sequence[str],
    *,
    cmap: str = "YlGnBu",
    vmin: float = 0.0,
    vmax: float | None = None,
    annotate: bool = False,
    show_ylabels: bool = True,
    xlabel_fontsize: float = 8.0,
    ylabel_fontsize: float = 8.0,
    rotation: float = 42.0,
) -> Any:
    """Render an alignment matrix on a Matplotlib Axes with top x-ticks for English source."""
    resolved_vmax = vmax if vmax is not None else max(float(matrix.max()), 0.35)
    im = ax.imshow(
        matrix,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
        vmin=vmin,
        vmax=resolved_vmax,
    )

    ax.set_xticks(np.arange(len(src_tokens)))
    ax.set_xticklabels(
        src_tokens,
        rotation=rotation,
        ha="left",
        rotation_mode="anchor",
        fontsize=xlabel_fontsize,
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")

    ax.set_yticks(np.arange(len(tgt_tokens)))
    if show_ylabels:
        ax.set_yticklabels(tgt_tokens, fontsize=ylabel_fontsize)
    else:
        ax.set_yticklabels([])

    # Subtle grid borders between token cells
    ax.set_xticks(np.arange(-0.5, len(src_tokens), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tgt_tokens), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.55)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)

    if annotate and matrix.shape[0] <= 18 and matrix.shape[1] <= 18:
        threshold = resolved_vmax * 0.52
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = float(matrix[i, j])
                if val >= 0.08:
                    txt_color = "#FFFFFF" if val >= threshold else "#1F2933"
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}".lstrip("0") if val < 1.0 else "1.0",
                        ha="center",
                        va="center",
                        fontsize=5.8,
                        color=txt_color,
                    )
    return im


def _select_granularity(
    ext: AttentionExtraction, granularity: str
) -> tuple[np.ndarray, list[str], list[str], dict[str, float]]:
    if granularity == "subword":
        return ext.subword_attn, ext.src_subwords, ext.tgt_subwords, ext.stats_subword
    return ext.word_attn, ext.src_words, ext.tgt_words, ext.stats_word


def _save_figure(fig: plt.Figure, save_prefix: str | Path) -> dict[str, str]:
    prefix = Path(save_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = prefix.with_suffix(".pdf")
    png_path = prefix.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return {"pdf": str(pdf_path), "png": str(png_path)}


def plot_attention_heatmap(
    ext: AttentionExtraction,
    save_prefix: str | Path,
    *,
    granularity: str = "word",
    title: str | None = None,
    annotate: bool = False,
) -> dict[str, str]:
    """Plot a single Attention Heatmap (word or subword level) as 300 DPI PDF & PNG."""
    _setup_matplotlib_fonts()
    mat, src_toks, tgt_toks, stats = _select_granularity(ext, granularity)
    n_t, n_s = mat.shape
    fig_w = max(5.2, min(11.5, 0.38 * n_s + 2.2))
    fig_h = max(4.2, min(10.5, 0.34 * n_t + 2.1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)

    im = _draw_single_heatmap_on_ax(
        ax,
        mat,
        src_toks,
        tgt_toks,
        vmax=max(float(mat.max()), 0.5),
        annotate=annotate,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Attention Weight", fontsize=8.0)

    head_title = (
        title
        if title is not None
        else f"{ext.model_label} [{ext.selected_layer_label}] ({ext.strategy}, k={ext.beam_size}, α={ext.length_penalty})"
    )
    ax.set_title(
        f"{head_title}\n"
        f"Entropy={stats['mean_entropy']:.2f} | Peak={stats['mean_max_weight']:.2f} | "
        f"Spearman ρ={stats['monotonicity_spearman']:.2f} | <bos/eos>={stats['special_token_mass']:.2f}",
        fontsize=8.6,
        pad=14,
    )
    fig.text(
        0.5,
        0.005,
        f"Prediction: {ext.translation}",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#334155",
        style="italic",
    )
    return _save_figure(fig, save_prefix)


def plot_side_by_side_attention(
    lstm_ext: AttentionExtraction,
    tf_ext: AttentionExtraction,
    save_prefix: str | Path,
    *,
    reference: str | None = None,
    granularity: str = "word",
    title: str | None = None,
    annotate: bool = False,
) -> dict[str, str]:
    """Plot Seq2Seq Bi-LSTM (Luong) vs. Transformer cross-attention side-by-side."""
    _setup_matplotlib_fonts()
    mat_l, src_l, tgt_l, st_l = _select_granularity(lstm_ext, granularity)
    mat_t, src_t, tgt_t, st_t = _select_granularity(tf_ext, granularity)

    max_s = max(len(src_l), len(src_t))
    max_t = max(len(tgt_l), len(tgt_t))
    fig_w = max(10.8, min(14.8, 0.48 * max_s + 4.8))
    fig_h = max(5.4, min(10.2, 0.34 * max_t + 3.0))

    fig, (ax_l, ax_t) = plt.subplots(
        1,
        2,
        figsize=(fig_w, fig_h),
        dpi=300,
        gridspec_kw={"wspace": 0.38},
    )
    fig.subplots_adjust(top=0.77 if title else 0.85, bottom=0.14)
    shared_vmax = max(float(mat_l.max()), float(mat_t.max()), 0.5)

    _draw_single_heatmap_on_ax(
        ax_l,
        mat_l,
        src_l,
        tgt_l,
        vmax=shared_vmax,
        annotate=annotate,
        xlabel_fontsize=7.6,
        ylabel_fontsize=7.8,
    )
    ax_l.set_title(
        f"(a) {lstm_ext.model_label} (k={lstm_ext.beam_size}, α={lstm_ext.length_penalty})\n"
        f"Ent={st_l['mean_entropy']:.2f} | Peak={st_l['mean_max_weight']:.2f} | ρ={st_l['monotonicity_spearman']:.2f}",
        fontsize=8.2,
        pad=14,
        color="#7A2E0E",
        fontweight="bold",
    )

    im_t = _draw_single_heatmap_on_ax(
        ax_t,
        mat_t,
        src_t,
        tgt_t,
        vmax=shared_vmax,
        annotate=annotate,
        xlabel_fontsize=7.6,
        ylabel_fontsize=7.8,
    )
    tf_short_layer = (
        f"Layer {tf_ext.selected_layer + 1}"
        if tf_ext.selected_layer is not None
        else tf_ext.selected_layer_label
    )
    ax_t.set_title(
        f"(b) {tf_ext.model_label} — {tf_short_layer} (k={tf_ext.beam_size}, α={tf_ext.length_penalty})\n"
        f"Ent={st_t['mean_entropy']:.2f} | Peak={st_t['mean_max_weight']:.2f} | "
        f"ρ={st_t['monotonicity_spearman']:.2f} | <bos/eos>={st_t['special_token_mass']:.2f}",
        fontsize=8.2,
        pad=14,
        color="#0B4F6C",
        fontweight="bold",
    )

    cbar = fig.colorbar(im_t, ax=[ax_l, ax_t], fraction=0.022, pad=0.025)
    cbar.set_label("Attention Weight", fontsize=8.0)

    if title:
        fig.suptitle(title, fontsize=10.4, fontweight="bold", y=0.985)

    footer_lines = [
        f"SRC:  {tf_ext.src_text}",
        f"LSTM: {lstm_ext.translation}",
        f"TF:   {tf_ext.translation}",
    ]
    if reference:
        footer_lines.insert(1, f"REF:  {reference}")

    fig.text(
        0.02,
        0.105,
        "\n".join(footer_lines),
        ha="left",
        va="top",
        fontsize=7.6,
        color="#1E293B",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )
    return _save_figure(fig, save_prefix)


def plot_transformer_multihead_grid(
    tf_ext: AttentionExtraction,
    save_prefix: str | Path,
    *,
    layer_idx: int | None = None,
    granularity: str = "word",
    title: str | None = None,
) -> dict[str, str]:
    """Plot all attention heads (e.g. 2x2 grid for 4 heads) of one Transformer Decoder layer."""
    _setup_matplotlib_fonts()
    if tf_ext.tf_all_cross_word is None or tf_ext.tf_all_cross_subword is None:
        raise ValueError("AttentionExtraction does not contain Transformer layer/head tensors.")

    all_tensor = tf_ext.tf_all_cross_subword if granularity == "subword" else tf_ext.tf_all_cross_word
    src_toks = tf_ext.src_subwords if granularity == "subword" else tf_ext.src_words
    tgt_toks = tf_ext.tgt_subwords if granularity == "subword" else tf_ext.tgt_words

    resolved_layer = (
        layer_idx
        if layer_idx is not None
        else (tf_ext.selected_layer if tf_ext.selected_layer is not None else all_tensor.shape[0] - 1)
    )
    heads_mat = all_tensor[resolved_layer]  # (num_heads, T, S)
    num_heads = heads_mat.shape[0]
    ncols = 2 if num_heads > 1 else 1
    nrows = (num_heads + ncols - 1) // ncols

    fig_w = max(9.0, 0.44 * len(src_toks) * ncols + 2.4)
    fig_h = max(4.6 * nrows, 0.30 * len(tgt_toks) * nrows + 2.4)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(min(fig_w, 13.5), min(fig_h, 11.5)),
        dpi=300,
        gridspec_kw={"wspace": 0.28, "hspace": 0.45},
    )
    axes_flat = np.atleast_1d(axes).ravel()
    vmax = max(float(heads_mat.max()), 0.5)

    last_im = None
    for h_idx in range(num_heads):
        ax = axes_flat[h_idx]
        h_mat = heads_mat[h_idx]
        h_stat = compute_alignment_stats(h_mat)
        last_im = _draw_single_heatmap_on_ax(
            ax,
            h_mat,
            src_toks,
            tgt_toks,
            vmax=vmax,
            show_ylabels=(h_idx % ncols == 0),
            xlabel_fontsize=7.3,
            ylabel_fontsize=7.5,
        )
        ax.set_title(
            f"Head {h_idx + 1} | Ent={h_stat['mean_entropy']:.2f} | Peak={h_stat['mean_max_weight']:.2f} | ρ={h_stat['monotonicity_spearman']:.2f}",
            fontsize=8.1,
            pad=10,
            fontweight="bold",
        )

    for extra_ax in axes_flat[num_heads:]:
        extra_ax.set_visible(False)

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=list(axes_flat[:num_heads]), fraction=0.02, pad=0.025)
        cbar.set_label("Attention Weight", fontsize=8.0)

    sink_mass = (
        tf_ext.tf_layer_stats_word[resolved_layer]["special_token_mass"]
        if resolved_layer < len(tf_ext.tf_layer_stats_word)
        else 0.0
    )
    suptitle_txt = (
        title
        if title is not None
        else (
            f"Transformer Cross-Attention Multi-Head Specialization — Decoder Layer {resolved_layer + 1} "
            f"(Avg <bos/eos> sink mass={sink_mass:.2f})"
        )
    )
    fig.suptitle(suptitle_txt, fontsize=9.8, fontweight="bold", y=1.03)
    return _save_figure(fig, save_prefix)


def plot_transformer_layer_progression(
    tf_ext: AttentionExtraction,
    save_prefix: str | Path,
    *,
    granularity: str = "word",
    title: str | None = None,
) -> dict[str, str]:
    """Plot head-averaged Transformer Cross-Attention across all Decoder layers (L1 -> LN)."""
    _setup_matplotlib_fonts()
    if tf_ext.tf_all_cross_word is None or tf_ext.tf_all_cross_subword is None:
        raise ValueError("AttentionExtraction does not contain Transformer layer/head tensors.")

    all_tensor = tf_ext.tf_all_cross_subword if granularity == "subword" else tf_ext.tf_all_cross_word
    src_toks = tf_ext.src_subwords if granularity == "subword" else tf_ext.src_words
    tgt_toks = tf_ext.tgt_subwords if granularity == "subword" else tf_ext.tgt_words

    layer_means = all_tensor.mean(axis=1)  # (num_layers, T, S)
    num_layers = layer_means.shape[0]
    ncols = 2 if num_layers > 1 else 1
    nrows = (num_layers + ncols - 1) // ncols

    fig_w = max(9.0, 0.44 * len(src_toks) * ncols + 2.4)
    fig_h = max(4.6 * nrows, 0.30 * len(tgt_toks) * nrows + 2.4)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(min(fig_w, 13.5), min(fig_h, 11.5)),
        dpi=300,
        gridspec_kw={"wspace": 0.28, "hspace": 0.45},
    )
    axes_flat = np.atleast_1d(axes).ravel()
    vmax = max(float(layer_means.max()), 0.5)

    last_im = None
    for l_idx in range(num_layers):
        ax = axes_flat[l_idx]
        l_mat = layer_means[l_idx]
        sp_mass = (
            tf_ext.tf_layer_stats_word[l_idx]["special_token_mass"]
            if l_idx < len(tf_ext.tf_layer_stats_word)
            else 0.0
        )
        l_stat = compute_alignment_stats(l_mat, special_token_mass=sp_mass)
        last_im = _draw_single_heatmap_on_ax(
            ax,
            l_mat,
            src_toks,
            tgt_toks,
            vmax=vmax,
            show_ylabels=(l_idx % ncols == 0),
            xlabel_fontsize=7.3,
            ylabel_fontsize=7.5,
        )
        tag = " ★ Sharpest" if tf_ext.selected_layer == l_idx else ""
        ax.set_title(
            f"Decoder Layer {l_idx + 1}{tag} | Ent={l_stat['mean_entropy']:.2f} | "
            f"Peak={l_stat['mean_max_weight']:.2f} | <bos/eos>={l_stat['special_token_mass']:.2f}",
            fontsize=8.0,
            pad=10,
            fontweight="bold",
        )

    for extra_ax in axes_flat[num_layers:]:
        extra_ax.set_visible(False)

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=list(axes_flat[:num_layers]), fraction=0.02, pad=0.025)
        cbar.set_label("Head-Averaged Attention Weight", fontsize=8.0)

    suptitle_txt = (
        title
        if title is not None
        else f"Transformer Pre-LN Cross-Attention Progression Across Layers (k={tf_ext.beam_size}, α={tf_ext.length_penalty})"
    )
    fig.suptitle(suptitle_txt, fontsize=9.8, fontweight="bold", y=1.03)
    return _save_figure(fig, save_prefix)
