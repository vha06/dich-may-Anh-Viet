"""Unit tests for BPE-to-word attention aggregation, extraction, and heatmap rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pytest
import torch

from src.data.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, BaseTokenizer
from src.models.seq2seq_lstm.seq2seq import Seq2SeqLSTM
from src.models.transformer import build_transformer
from src.visualization.attention_plot import (
    ModelBundle,
    aggregate_bpe_attention_to_words,
    compute_alignment_stats,
    extract_seq2seq_attention,
    extract_transformer_attention,
    plot_attention_heatmap,
    plot_side_by_side_attention,
    plot_transformer_layer_progression,
    plot_transformer_multihead_grid,
)


class _DummyBPETokenizer(BaseTokenizer):
    def __init__(self, id_to_tok: dict[int, str]) -> None:
        self._id_to_tok = dict(id_to_tok)
        self._tok_to_id = {v: k for k, v in self._id_to_tok.items()}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_tok)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_len: int | None = None,
    ) -> list[int]:
        base = [self._tok_to_id.get("a</w>", 4), self._tok_to_id.get("b</w>", 5)]
        return self._apply_special_and_truncate(
            base, self.bos_id, self.eos_id, add_special_tokens, max_len
        )

    def encode_tokens(
        self,
        text: str,
        add_special_tokens: bool = False,
        max_len: int | None = None,
    ) -> list[str]:
        return [self.id_to_token(i) for i in self.encode(text, add_special_tokens, max_len)]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        toks = [
            self.id_to_token(i).replace("</w>", "")
            for i in self._prepare_decode_ids(ids, skip_special_tokens)
        ]
        return " ".join(t for t in toks if t not in ("<pad>", "<bos>", "<eos>"))

    def id_to_token(self, token_id: int) -> str:
        return self._id_to_tok.get(int(token_id), "<unk>")

    def token_to_id(self, token: str) -> int:
        return self._tok_to_id.get(token, UNK_ID)


def test_aggregate_bpe_attention_to_words_conservation_and_filtering() -> None:
    src_tokens = ["<bos>", "Ar", "ti", "ficial</w>", "world</w>", "<eos>"]
    tgt_tokens = ["Nhân</w>", "tạ", "o</w>", "<eos>"]
    # Shape: (4, 6), each row sums to 1.0
    attn = np.array(
        [
            [0.10, 0.20, 0.30, 0.20, 0.15, 0.05],  # Nhân</w> -> Artificial sum=0.70, world=0.15, spec=0.15
            [0.05, 0.05, 0.05, 0.10, 0.70, 0.05],  # tạ
            [0.05, 0.15, 0.05, 0.10, 0.60, 0.05],  # o</w> -> avg over (tạ, o</w>) for world = 0.65
            [0.40, 0.10, 0.10, 0.10, 0.10, 0.20],  # <eos>
        ],
        dtype=np.float64,
    )

    word_attn, src_words, tgt_words, sp_mass = aggregate_bpe_attention_to_words(
        attn, src_tokens, tgt_tokens, include_special=False
    )
    assert src_words == ["Artificial", "world"]
    assert tgt_words == ["Nhân", "tạo"]
    assert word_attn.shape == (2, 2)
    assert np.allclose(word_attn.sum(axis=1), np.ones(2), atol=1e-6)
    # Row 0 before renorm: [0.70, 0.15] -> after renorm: [0.70/0.85, 0.15/0.85]
    assert np.isclose(word_attn[0, 0], 0.70 / 0.85, atol=1e-6)
    # Row 1 merged raw=[0.25, 0.65] -> after renorm: [0.25/0.90, 0.65/0.90]
    assert np.isclose(word_attn[1, 1], 0.65 / 0.90, atol=1e-6)
    # Special token mass averaged across content rows (0.15, 0.10, 0.10) = 0.1167
    assert np.isclose(sp_mass, (0.15 + 0.10 + 0.10) / 3.0, atol=1e-6)

    # include_special=True keeps boundary tokens cleanly
    full_attn, f_src, f_tgt, _ = aggregate_bpe_attention_to_words(
        attn, src_tokens, tgt_tokens, include_special=True
    )
    assert f_src == ["<bos>", "Artificial", "world", "<eos>"]
    assert f_tgt == ["Nhân", "tạo", "<eos>"]
    assert full_attn.shape == (3, 4)


def test_alignment_stats_sharp_vs_uniform() -> None:
    sharp = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.05, 0.05, 0.90]])
    uniform = np.full((3, 3), 1.0 / 3.0)
    st_sharp = compute_alignment_stats(sharp, special_token_mass=0.12)
    st_uni = compute_alignment_stats(uniform)
    assert st_sharp["mean_entropy"] < st_uni["mean_entropy"]
    assert st_sharp["mean_max_weight"] > st_uni["mean_max_weight"]
    assert st_sharp["monotonicity_spearman"] == 1.0
    assert st_sharp["special_token_mass"] == 0.12


def test_extract_and_plot_tiny_models_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(0)
    vocab = {
        PAD_ID: "<pad>",
        UNK_ID: "<unk>",
        BOS_ID: "<bos>",
        EOS_ID: "<eos>",
        4: "hello",
        5: "world</w>",
        6: "xin",
        7: "chào</w>",
    }
    tok = _DummyBPETokenizer(vocab)

    lstm_model = Seq2SeqLSTM(
        src_vocab_size=8,
        tgt_vocab_size=8,
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        bidirectional=True,
        dropout=0.0,
        pad_id=PAD_ID,
    ).eval()
    tf_model = build_transformer(
        src_vocab_size=8,
        tgt_vocab_size=8,
        d_model=16,
        num_heads=4,
        num_layers=2,
        d_ff=32,
        dropout=0.0,
        max_len=32,
        norm_first=True,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
    ).eval()

    lstm_bundle = ModelBundle(
        arch="seq2seq_lstm",
        experiment_name="test_lstm",
        model=lstm_model,
        cfg={},
        src_tokenizer=tok,
        tgt_tokenizer=tok,
        device=torch.device("cpu"),
        default_beam_size=2,
        default_length_penalty=0.6,
        default_max_len=8,
    )
    tf_bundle = ModelBundle(
        arch="transformer",
        experiment_name="test_tf",
        model=tf_model,
        cfg={},
        src_tokenizer=tok,
        tgt_tokenizer=tok,
        device=torch.device("cpu"),
        default_beam_size=2,
        default_length_penalty=1.0,
        default_max_len=8,
    )

    l_ext = extract_seq2seq_attention(lstm_bundle, "hello world", strategy="beam", beam_size=2)
    t_ext = extract_transformer_attention(tf_bundle, "hello world", strategy="beam", beam_size=2)

    assert l_ext.word_attn.ndim == 2 and l_ext.word_attn.size > 0
    assert t_ext.tf_all_cross_word is not None
    assert t_ext.tf_all_cross_word.shape[:2] == (2, 4)

    p1 = plot_attention_heatmap(l_ext, tmp_path / "single_lstm")
    p2 = plot_side_by_side_attention(l_ext, t_ext, tmp_path / "sbs", reference="xin chào")
    p3 = plot_transformer_multihead_grid(t_ext, tmp_path / "mh")
    p4 = plot_transformer_layer_progression(t_ext, tmp_path / "layers")

    for bundle_paths in (p1, p2, p3, p4):
        assert Path(bundle_paths["pdf"]).exists()
        assert Path(bundle_paths["png"]).exists()
