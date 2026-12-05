"""Stage `qualitative`: reproduce Figure 2 (Attention Maps) and Table 11 (Good/Bad examples)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from scripts.reproduce.common import (
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    _write_json,
    ensure_prerequisites,
    get_or_run_prediction,
    load_split_texts,
    resolve_model_paths,
    score_sentence_bleu,
)
from src.visualization.attention_plot import (
    extract_seq2seq_attention,
    extract_transformer_attention,
    load_model_bundle,
    plot_side_by_side_attention,
    plot_transformer_layer_progression,
    plot_transformer_multihead_grid,
)
from scripts.reproduce.common import load_tokenizers_from_dir

# 0-based indices on processed test split (tst2013, 1,268 sentences)
FIGURE2_INDICES: tuple[int, ...] = (286, 1112, 769, 1025)
FIGURE2_ROLES: dict[int, str] = {
    286: "shared_noun_phrase_reordering",
    1112: "adjective_noun_inversion_multihead",
    769: "contrast_lstm_mistranslation_vs_tf",
    1025: "contrast_lstm_early_truncation_vs_tf",
}

TABLE11_INDICES: tuple[int, ...] = (769, 1025, 319, 479, 942, 430)
TABLE11_ROLES: dict[int, str] = {
    769: "tot (TF sua loi ngu nghia LSTM)",
    1025: "tot (TF dich du 2 menh de, LSTM cat cut)",
    319: "tot (TF xu ly menh de dai/dao ngu, tham chieu)",
    479: "xau (ca 2 sai / dich thieu menh de & Iron Curtain)",
    942: "xau (loi thanh ngu cheer you on)",
    430: "xau (loi lap / liet ke danh tu)",
}


def run_attention_figure2(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str = "auto",
    tf_layer: str = "1",
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> dict[str, Any]:
    """Generate side-by-side attention maps (k=4, alpha=0.6, Decoder Layer 2) for #286/#1112/#769/#1025."""
    _, lstm_cfg_path, lstm_ckpt_path = resolve_model_paths("baseline_lstm", checkpoints_dir=checkpoints_dir)
    _, tf_cfg_path, tf_ckpt_path = resolve_model_paths("transformer_preln", checkpoints_dir=checkpoints_dir)

    lstm_bundle = load_model_bundle(lstm_ckpt_path, config_path=lstm_cfg_path, device=device)
    tf_bundle = load_model_bundle(tf_ckpt_path, config_path=tf_cfg_path, device=device)
    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    lstm_bundle.src_tokenizer = src_tok
    lstm_bundle.tgt_tokenizer = tgt_tok
    tf_bundle.src_tokenizer = src_tok
    tf_bundle.tgt_tokenizer = tgt_tok

    src_lines, ref_lines = load_split_texts(data_dir, "test")
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    for idx in FIGURE2_INDICES:
        src_text = src_lines[idx]
        ref_text = ref_lines[idx]

        l_ext = extract_seq2seq_attention(
            lstm_bundle,
            src_text,
            strategy="beam",
            beam_size=beam_size,
            length_penalty=length_penalty,
            include_special=False,
        )
        t_ext = extract_transformer_attention(
            tf_bundle,
            src_text,
            strategy="beam",
            beam_size=beam_size,
            length_penalty=length_penalty,
            tf_layer=tf_layer,
            include_special=False,
        )

        sbs_stem = figures_dir / f"attn_test_{idx}_side_by_side"
        sbs_paths = plot_side_by_side_attention(
            l_ext,
            t_ext,
            sbs_stem,
            reference=ref_text,
            granularity="word",
            title=f"IWSLT'15 En-Vi (test #{idx}, k={beam_size}, a={length_penalty}): Luong vs Transformer Pre-LN",
            annotate=True,
        )

        extra_plots: dict[str, Any] = {"side_by_side": sbs_paths}
        if idx == 1112:
            extra_plots["tf_multihead"] = plot_transformer_multihead_grid(
                t_ext,
                figures_dir / "attn_test_1112_tf_multihead",
                granularity="word",
            )
            extra_plots["tf_layers"] = plot_transformer_layer_progression(
                t_ext,
                figures_dir / "attn_test_1112_tf_layers",
                granularity="word",
            )

        print(
            f"  [Hinh 2 #{idx}] LSTM Ent={l_ext.stats_word['mean_entropy']:.2f} Peak={l_ext.stats_word['mean_max_weight']:.2f} "
            f"rho={l_ext.stats_word['monotonicity_spearman']:.2f} sink={l_ext.stats_word['special_token_mass']:.3f} | "
            f"TF({t_ext.selected_layer_label}) Ent={t_ext.stats_word['mean_entropy']:.2f} Peak={t_ext.stats_word['mean_max_weight']:.2f} "
            f"rho={t_ext.stats_word['monotonicity_spearman']:.2f} sink={t_ext.stats_word['special_token_mass']:.3f}",
            flush=True,
        )
        cases.append(
            {
                "test_index": idx,
                "role": FIGURE2_ROLES[idx],
                "src": src_text,
                "reference": ref_text,
                "lstm_translation": l_ext.translation,
                "tf_translation": t_ext.translation,
                "tf_selected_layer": t_ext.selected_layer_label,
                "lstm_stats_word": l_ext.stats_word,
                "tf_stats_word": t_ext.stats_word,
                "plots": extra_plots,
            }
        )

    return {
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "tf_layer": tf_layer,
        "cases": cases,
    }


def extract_table11_examples(
    *,
    src_lines: list[str],
    ref_lines: list[str],
    lstm_preds: list[str],
    tf_preds: list[str],
    indices: tuple[int, ...] = TABLE11_INDICES,
    csv_out_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract EN/REF/LSTM/TF with sentence-level SacreBLEU and word lengths for Table 11."""
    rows: list[dict[str, Any]] = []
    for idx in indices:
        src = src_lines[idx]
        ref = ref_lines[idx]
        lstm_hyp = lstm_preds[idx]
        tf_hyp = tf_preds[idx]
        rows.append(
            {
                "test_index": idx,
                "category": TABLE11_ROLES.get(idx, "example"),
                "src_words": len(src.split()),
                "ref_words": len(ref.split()),
                "lstm_words": len(lstm_hyp.split()),
                "tf_words": len(tf_hyp.split()),
                "lstm_sent_bleu": score_sentence_bleu(lstm_hyp, ref),
                "tf_sent_bleu": score_sentence_bleu(tf_hyp, ref),
                "src": src,
                "reference": ref,
                "lstm": lstm_hyp,
                "transformer": tf_hyp,
            }
        )

    if csv_out_path is not None:
        csv_out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else []
        with csv_out_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_stage_qualitative(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str = "auto",
    force: bool = False,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stage `qualitative`: Figure 2 (Attention Maps) and Table 11 (Good/Bad examples)."""
    ensure_prerequisites(data_dir, checkpoints_dir, ("baseline_lstm", "transformer_preln"))
    print("\n==================== STAGE: QUALITATIVE (Hinh 2 & Bang 11) ====================", flush=True)

    fig2 = run_attention_figure2(
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=device,
    )

    active_cache = model_cache if model_cache is not None else {}
    lstm_test = get_or_run_prediction(
        model_key="baseline_lstm",
        split="test",
        strategy="beam",
        beam_size=4,
        length_penalty=0.6,
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=device,
        force=force,
        compute_ppl=False,
        model_cache=active_cache,
    )
    tf_test = get_or_run_prediction(
        model_key="transformer_preln",
        split="test",
        strategy="beam",
        beam_size=4,
        length_penalty=0.6,
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=device,
        force=force,
        compute_ppl=False,
        model_cache=active_cache,
    )

    csv_path = output_dir / "table11_qualitative.csv"
    table11 = extract_table11_examples(
        src_lines=lstm_test["src_lines"],
        ref_lines=lstm_test["references"],
        lstm_preds=lstm_test["predictions"],
        tf_preds=tf_test["predictions"],
        csv_out_path=csv_path,
    )
    print(f"[Bang 11] Da xuat {len(table11)} vi du dinh tinh -> {csv_path}", flush=True)

    payload = {
        "stage": "qualitative",
        "figure2_attention": fig2,
        "table11_qualitative": table11,
        "table11_csv": str(csv_path),
    }
    _write_json(output_dir / "stage_qualitative.json", payload)
    return payload
