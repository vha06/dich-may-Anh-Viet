"""CLI translation + Attention Map visualization for Seq2Seq Luong & Transformer Pre-LN."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.visualization.attention_plot import (
    AttentionExtraction,
    ModelBundle,
    extract_seq2seq_attention,
    extract_transformer_attention,
    load_model_bundle,
    plot_attention_heatmap,
    plot_side_by_side_attention,
    plot_transformer_layer_progression,
    plot_transformer_multihead_grid,
)

DEFAULT_LSTM_CKPT = Path("checkpoints/hung_baseline_lstm/baseline_lstm_best.pt")
DEFAULT_LSTM_CFG = Path("configs/baseline_lstm.yaml")
DEFAULT_TF_CKPT = Path("checkpoints/transformer_small_preln/best_model.pt")
DEFAULT_TF_CFG = Path("configs/transformer_small_preln.yaml")
DEFAULT_OUTPUT_DIR = Path("outputs/analysis/attention")
DEFAULT_DOCS_ASSETS_DIR = Path("docs/analysis/assets")

DEFAULT_TEST_SRC = Path("data/processed/test.en")
DEFAULT_TEST_TGT = Path("data/processed/test.vi")

# Curated tst2013 sentences highlighting reordering & error contrast
DEFAULT_GALLERY_INDICES = (286, 1112, 769, 1025)
GALLERY_ROLES = {
    286: "shared_noun_phrase_reordering",
    1112: "adjective_noun_inversion_multihead",
    769: "contrast_lstm_mistranslation_vs_tf",
    1025: "contrast_lstm_early_truncation_vs_tf",
}


def _resolve_decode_params(args: argparse.Namespace) -> tuple[int | None, float | None]:
    """Use explicit CLI decoding overrides or fall back to each model YAML's (4, 0.6)."""
    return args.beam_size, args.length_penalty


def _extraction_summary_dict(ext: AttentionExtraction) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arch": ext.arch,
        "model_label": ext.model_label,
        "strategy": ext.strategy,
        "beam_size": ext.beam_size,
        "length_penalty": ext.length_penalty,
        "selected_layer": ext.selected_layer,
        "selected_layer_label": ext.selected_layer_label,
        "translation": ext.translation,
        "src_words": ext.src_words,
        "tgt_words": ext.tgt_words,
        "src_subwords": ext.src_subwords,
        "tgt_subwords": ext.tgt_subwords,
        "stats_word": ext.stats_word,
        "stats_subword": ext.stats_subword,
    }
    if ext.tf_layer_stats_word:
        out["tf_layer_stats_word"] = ext.tf_layer_stats_word
    return out


def _copy_to_docs_assets(src_png: str | Path, docs_dir: Path, target_name: str) -> str:
    docs_dir.mkdir(parents=True, exist_ok=True)
    dst = docs_dir / target_name
    shutil.copy2(Path(src_png), dst)
    return str(dst)


def run_quantitative_alignment_audit(
    lstm_bundle: ModelBundle,
    tf_bundle: ModelBundle,
    src_lines: Sequence[str],
    *,
    num_sentences: int = 50,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    tf_layer: str = "best",
) -> dict[str, Any]:
    """Compute corpus-slice alignment entropy, peak focus, sink mass, and monotonicity."""
    # Filter to 8-30 word sentences for clean linguistic comparison
    selected_indices: list[int] = []
    for idx, line in enumerate(src_lines):
        n_w = len(line.split())
        if 8 <= n_w <= 30:
            selected_indices.append(idx)
        if len(selected_indices) >= num_sentences:
            break

    lstm_stats_list: list[dict[str, float]] = []
    tf_primary_stats: list[dict[str, float]] = []
    tf_per_layer_stats: dict[int, list[dict[str, float]]] = {}
    tf_head_stats: dict[int, list[dict[str, float]]] = {}
    selected_layer_counts: dict[int, int] = {}

    for idx in selected_indices:
        src_text = src_lines[idx]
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
        lstm_stats_list.append(l_ext.stats_word)
        tf_primary_stats.append(t_ext.stats_word)
        if t_ext.selected_layer is not None:
            selected_layer_counts[t_ext.selected_layer] = (
                selected_layer_counts.get(t_ext.selected_layer, 0) + 1
            )
        for l_idx, st in enumerate(t_ext.tf_layer_stats_word):
            tf_per_layer_stats.setdefault(l_idx, []).append(st)

        # Also track individual heads of Transformer's sharpest layer
        if t_ext.tf_all_cross_word is not None:
            rep_layer = t_ext.selected_layer if t_ext.selected_layer is not None else 2
            from src.visualization.attention_plot import compute_alignment_stats

            for h_idx in range(t_ext.tf_all_cross_word.shape[1]):
                h_stat = compute_alignment_stats(t_ext.tf_all_cross_word[rep_layer, h_idx])
                tf_head_stats.setdefault(h_idx, []).append(h_stat)

    def _agg(rows: Sequence[dict[str, float]]) -> dict[str, float]:
        keys = ("mean_entropy", "normalized_entropy", "mean_max_weight", "special_token_mass", "monotonicity_spearman")
        return {
            f"{k}_mean": round(float(np.mean([r[k] for r in rows])), 4) for k in keys
        } | {
            f"{k}_std": round(float(np.std([r[k] for r in rows])), 4) for k in keys
        }

    return {
        "num_sentences": len(selected_indices),
        "test_indices": selected_indices,
        "seq2seq_luong_word": _agg(lstm_stats_list),
        "transformer_primary_word": _agg(tf_primary_stats),
        "transformer_selected_layer_hist": {
            f"layer_{k + 1}": v for k, v in sorted(selected_layer_counts.items())
        },
        "transformer_by_layer_word": {
            f"layer_{l_idx + 1}": _agg(rows)
            for l_idx, rows in sorted(tf_per_layer_stats.items())
        },
        "transformer_selected_layer_heads_word": {
            f"head_{h_idx + 1}": _agg(rows)
            for h_idx, rows in sorted(tf_head_stats.items())
        },
    }


def run_gallery(
    args: argparse.Namespace,
    lstm_bundle: ModelBundle,
    tf_bundle: ModelBundle,
) -> int:
    """Generate curated comparison figures, multi-head & layer grids, and 50-sent benchmark."""
    src_lines = DEFAULT_TEST_SRC.read_text(encoding="utf-8").splitlines()
    tgt_lines = DEFAULT_TEST_TGT.read_text(encoding="utf-8").splitlines()

    indices = list(args.test_indices or DEFAULT_GALLERY_INDICES)
    shared_k, shared_lp = _resolve_decode_params(args)
    lstm_k, lstm_lp = shared_k, shared_lp
    tf_k, tf_lp = shared_k, shared_lp

    gallery_records: list[dict[str, Any]] = []
    docs_assets = Path(args.docs_assets_dir)

    print(f"=== Generating Phase 5 Attention Gallery ({len(indices)} curated test sentences) ===", flush=True)
    for pos, idx in enumerate(indices):
        src_text = src_lines[idx]
        ref_text = tgt_lines[idx]
        role = GALLERY_ROLES.get(idx, f"case_{idx}")

        l_ext = extract_seq2seq_attention(
            lstm_bundle,
            src_text,
            strategy=args.strategy,
            beam_size=lstm_k,
            length_penalty=lstm_lp,
            include_special=args.include_special,
        )
        t_ext = extract_transformer_attention(
            tf_bundle,
            src_text,
            strategy=args.strategy,
            beam_size=tf_k,
            length_penalty=tf_lp,
            tf_layer=args.tf_layer,
            include_special=args.include_special,
        )

        sbs_paths = plot_side_by_side_attention(
            l_ext,
            t_ext,
            args.output_dir / f"case_{pos + 1}_test_{idx}_side_by_side",
            reference=ref_text,
            granularity=args.granularity,
            title=f"IWSLT'15 En–Vi (test #{idx}): Seq2Seq Luong vs. Transformer Pre-LN",
            annotate=True,
        )
        copied_sbs = _copy_to_docs_assets(
            sbs_paths["png"],
            docs_assets,
            f"attn_case_{pos + 1}_test_{idx}_side_by_side.png",
        )

        extra_plots: dict[str, Any] = {"side_by_side": sbs_paths, "docs_asset_sbs": copied_sbs}
        # Save Multi-Head & Layer Progression grids on primary qualitative cases (first 2 gallery sentences)
        if pos in (0, 1):
            mh_paths = plot_transformer_multihead_grid(
                t_ext,
                args.output_dir / f"case_{pos + 1}_test_{idx}_tf_multihead",
                granularity=args.granularity,
            )
            ly_paths = plot_transformer_layer_progression(
                t_ext,
                args.output_dir / f"case_{pos + 1}_test_{idx}_tf_layers",
                granularity=args.granularity,
            )
            extra_plots["tf_multihead"] = mh_paths
            extra_plots["tf_layers"] = ly_paths
            if pos == 1:
                extra_plots["docs_asset_mh"] = _copy_to_docs_assets(
                    mh_paths["png"], docs_assets, f"attn_test_{idx}_tf_multihead.png"
                )
                extra_plots["docs_asset_layers"] = _copy_to_docs_assets(
                    ly_paths["png"], docs_assets, f"attn_test_{idx}_tf_layers.png"
                )

        print(
            f"  [#{idx} {role}] SRC={src_text[:55]}... | "
            f"LSTM Ent={l_ext.stats_word['mean_entropy']:.2f} | "
            f"TF({t_ext.selected_layer_label}) Ent={t_ext.stats_word['mean_entropy']:.2f}",
            flush=True,
        )
        gallery_records.append(
            {
                "test_index": idx,
                "role": role,
                "src": src_text,
                "reference": ref_text,
                "lstm": _extraction_summary_dict(l_ext),
                "transformer": _extraction_summary_dict(t_ext),
                "plots": extra_plots,
            }
        )

    audit = {}
    if args.audit_sentences > 0:
        print(
            f"\n=== Running Quantitative Alignment Audit ({args.audit_sentences} tst2013 sentences, 8-30 words) ===",
            flush=True,
        )
        audit = run_quantitative_alignment_audit(
            lstm_bundle,
            tf_bundle,
            src_lines,
            num_sentences=args.audit_sentences,
            beam_size=shared_k if shared_k is not None else 4,
            length_penalty=shared_lp if shared_lp is not None else 0.6,
            tf_layer=args.tf_layer,
        )
        print(
            "  [AUDIT] LSTM Word Ent={le:.3f} (Peak={lp:.3f}, rho={lr:.3f}) | "
            "TF Sharpest Ent={te:.3f} (Peak={tp:.3f}, rho={tr:.3f}, sink={ts:.3f})".format(
                le=audit["seq2seq_luong_word"]["mean_entropy_mean"],
                lp=audit["seq2seq_luong_word"]["mean_max_weight_mean"],
                lr=audit["seq2seq_luong_word"]["monotonicity_spearman_mean"],
                te=audit["transformer_primary_word"]["mean_entropy_mean"],
                tp=audit["transformer_primary_word"]["mean_max_weight_mean"],
                tr=audit["transformer_primary_word"]["monotonicity_spearman_mean"],
                ts=audit["transformer_primary_word"]["special_token_mass_mean"],
            ),
            flush=True,
        )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "granularity": args.granularity,
        "include_special": args.include_special,
        "tf_layer_rule": args.tf_layer,
        "gallery_cases": gallery_records,
        "quantitative_audit": audit,
    }
    summary_path = args.output_dir / "attention_gallery_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[COMPLETE] Summary saved -> {summary_path}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate English -> Vietnamese and export Attention Map heatmaps."
    )
    parser.add_argument("--text", type=str, default=None, help="Source English sentence.")
    parser.add_argument(
        "--gallery",
        action="store_true",
        help="Generate Phase 5 curated tst2013 attention comparison gallery & audit.",
    )
    parser.add_argument(
        "--test-indices",
        type=int,
        nargs="+",
        default=None,
        help="Custom tst2013 sentence indices for --gallery mode.",
    )
    parser.add_argument(
        "--audit-sentences",
        type=int,
        default=50,
        help="Number of 8-30w tst2013 sentences for quantitative sharpness audit in --gallery.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["lstm", "transformer", "both"],
        default="both",
        help="Which model(s) to run (default: both).",
    )
    parser.add_argument("--lstm-checkpoint", type=Path, default=DEFAULT_LSTM_CKPT)
    parser.add_argument("--lstm-config", type=Path, default=DEFAULT_LSTM_CFG)
    parser.add_argument("--tf-checkpoint", type=Path, default=DEFAULT_TF_CKPT)
    parser.add_argument("--tf-config", type=Path, default=DEFAULT_TF_CFG)
    parser.add_argument("--strategy", type=str, choices=["beam", "greedy"], default="beam")
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--length-penalty", type=float, default=None)
    parser.add_argument(
        "--granularity",
        type=str,
        choices=["word", "subword"],
        default="word",
        help="Aggregate BPE subwords to whole words or show raw subwords.",
    )
    parser.add_argument(
        "--tf-layer",
        type=str,
        default="best",
        help="Transformer cross-attention layer: best | last | top2 | all | 0..3.",
    )
    parser.add_argument(
        "--include-special",
        action="store_true",
        help="Keep <bos>/<eos> tokens in heatmaps instead of computing sink mass separately.",
    )
    parser.add_argument("--save-multihead", action="store_true")
    parser.add_argument("--save-layers", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--docs-assets-dir", type=Path, default=DEFAULT_DOCS_ASSETS_DIR)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if not args.gallery and not args.text:
        raise SystemExit("Please specify either --text '...' or --gallery.")

    need_lstm = args.gallery or args.model in ("lstm", "both")
    need_tf = args.gallery or args.model in ("transformer", "both")

    lstm_bundle = (
        load_model_bundle(args.lstm_checkpoint, args.lstm_config, device=args.device)
        if need_lstm
        else None
    )
    tf_bundle = (
        load_model_bundle(args.tf_checkpoint, args.tf_config, device=args.device)
        if need_tf
        else None
    )

    if args.gallery:
        assert lstm_bundle is not None and tf_bundle is not None
        return run_gallery(args, lstm_bundle, tf_bundle)

    assert args.text is not None
    shared_k, shared_lp = _resolve_decode_params(args)
    lstm_k, lstm_lp = shared_k, shared_lp
    tf_k, tf_lp = shared_k, shared_lp

    l_ext: AttentionExtraction | None = None
    t_ext: AttentionExtraction | None = None
    if lstm_bundle is not None:
        l_ext = extract_seq2seq_attention(
            lstm_bundle,
            args.text,
            strategy=args.strategy,
            beam_size=lstm_k,
            length_penalty=lstm_lp,
            include_special=args.include_special,
        )
        print(f"[Seq2Seq Bi-LSTM] {l_ext.translation}", flush=True)
    if tf_bundle is not None:
        t_ext = extract_transformer_attention(
            tf_bundle,
            args.text,
            strategy=args.strategy,
            beam_size=tf_k,
            length_penalty=tf_lp,
            tf_layer=args.tf_layer,
            include_special=args.include_special,
        )
        print(f"[Transformer Pre-LN ({t_ext.selected_layer_label})] {t_ext.translation}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if l_ext is not None and t_ext is not None:
        sbs = plot_side_by_side_attention(
            l_ext,
            t_ext,
            args.output_dir / "custom_side_by_side",
            granularity=args.granularity,
            title="En–Vi Attention Comparison: Seq2Seq Luong vs. Transformer Pre-LN",
            annotate=True,
        )
        print(f"[SAVED] Side-by-side heatmap -> {sbs}", flush=True)
    elif l_ext is not None:
        saved = plot_attention_heatmap(
            l_ext, args.output_dir / "custom_lstm", granularity=args.granularity, annotate=True
        )
        print(f"[SAVED] LSTM heatmap -> {saved}", flush=True)
    elif t_ext is not None:
        saved = plot_attention_heatmap(
            t_ext, args.output_dir / "custom_transformer", granularity=args.granularity, annotate=True
        )
        print(f"[SAVED] Transformer heatmap -> {saved}", flush=True)

    if t_ext is not None and args.save_multihead:
        mh = plot_transformer_multihead_grid(
            t_ext, args.output_dir / "custom_tf_multihead", granularity=args.granularity
        )
        print(f"[SAVED] Transformer Multi-Head grid -> {mh}", flush=True)
    if t_ext is not None and args.save_layers:
        ly = plot_transformer_layer_progression(
            t_ext, args.output_dir / "custom_tf_layers", granularity=args.granularity
        )
        print(f"[SAVED] Transformer Layer grid -> {ly}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
