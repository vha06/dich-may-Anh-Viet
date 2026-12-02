"""Phase 4 Ablation #4: Beam Search decoding sweep (beam_size & length_penalty).

Evaluates `ha_transformer_small_preln` (`checkpoints/transformer_small_preln/best_model.pt`)
strictly on `val` (`tst2012`) across:
  - Sweep 1: `beam_size` k in {1, 2, 4, 6} at `length_penalty=0.6`
  - Sweep 2: `length_penalty` alpha in {0.0, 0.6, 0.8, 1.0, 1.2} at `beam_size=4`
  - Optional joint verification `(k*, alpha*)` on `val` if both sweeps shift
  - Cross-session GPU speed stability check (re-running val greedy if k=4 drift > threshold)
  - Single confirmation on `test` (`tst2013`) with Paired Bootstrap (`N=1000`) & 2-panel ACL PDF.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import sacrebleu
from sacrebleu.significance import PairedTest
import torch

from scripts.evaluate import evaluate_checkpoint
from src.evaluation.metrics import DEFAULT_TOKENIZE, compute_corpus_bleu

BUCKET_ORDER = ("1-10", "11-20", "21-35", ">35")
BEAM_SIZES = (1, 2, 4, 6)
LENGTH_PENALTIES = (0.0, 0.6, 0.8, 1.0, 1.2)

DEFAULT_CHECKPOINT = Path("checkpoints/transformer_small_preln/best_model.pt")
DEFAULT_CONFIG = Path("configs/transformer_small_preln.yaml")
DEFAULT_BASELINE_EVAL_DIR = Path("outputs/transformer_small_preln")
DEFAULT_OUTPUT_DIR = Path("outputs/ablation/decoding")


def _alpha_tag(alpha: float) -> str:
    return f"{float(alpha):.1f}"


def _is_valid_cached_eval(
    payload: dict[str, Any],
    *,
    split: str,
    strategy: str,
    beam_size: int,
    length_penalty: float,
    max_batches: int | None,
) -> bool:
    if payload.get("split") != split or payload.get("strategy") != strategy:
        return False
    if int(payload.get("beam_size", -1)) != int(beam_size):
        return False
    if abs(float(payload.get("length_penalty", -999.0)) - float(length_penalty)) > 1e-6:
        return False
    translations = payload.get("translations")
    if not isinstance(translations, list) or not translations:
        return False
    if max_batches is None:
        expected_n = 1553 if split == "val" else 1268
        if len(translations) != expected_n:
            return False
    return True


def _load_or_run_eval(
    *,
    cache_path: Path,
    checkpoint: Path,
    config: Path,
    split: str,
    strategy: str,
    beam_size: int,
    length_penalty: float,
    device: str,
    max_batches: int | None,
    force: bool,
    baseline_fallback_path: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Load an existing matching eval JSON or run `evaluate_checkpoint` cleanly."""
    if not force:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if _is_valid_cached_eval(
                cached,
                split=split,
                strategy=strategy,
                beam_size=beam_size,
                length_penalty=length_penalty,
                max_batches=max_batches,
            ):
                print(
                    f"[CACHE] Reusing {cache_path} "
                    f"(bleu={cached['bleu']:.2f}, alpha={cached['length_penalty']}, "
                    f"sps={cached['sentences_per_sec']})",
                    flush=True,
                )
                return cached, f"cache:{cache_path}"

        if max_batches is None and baseline_fallback_path is not None and baseline_fallback_path.exists():
            base_payload = json.loads(baseline_fallback_path.read_text(encoding="utf-8"))
            if _is_valid_cached_eval(
                base_payload,
                split=split,
                strategy=strategy,
                beam_size=beam_size,
                length_penalty=length_penalty,
                max_batches=None,
            ):
                print(
                    f"[BASELINE] Reusing {baseline_fallback_path} "
                    f"(bleu={base_payload['bleu']:.2f}, alpha={base_payload['length_penalty']}, "
                    f"sps={base_payload['sentences_per_sec']})",
                    flush=True,
                )
                return base_payload, f"baseline:{baseline_fallback_path}"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit None checks preserve alpha == 0.0 without falsy fallback.
    resolved_lp = 0.0 if strategy == "greedy" else float(length_penalty)
    resolved_k = 1 if strategy == "greedy" else int(beam_size)
    print(
        f"[RUN] split={split} | strategy={strategy} | beam_size={resolved_k} | "
        f"length_penalty={resolved_lp} -> {cache_path}",
        flush=True,
    )
    payload = evaluate_checkpoint(
        checkpoint_path=checkpoint,
        split=split,
        strategy=strategy,
        beam_size=resolved_k,
        length_penalty=resolved_lp,
        device=device,
        output_path=cache_path,
        max_batches=max_batches,
        config_path=config,
        compute_loss=False,
    )
    if abs(float(payload["length_penalty"]) - resolved_lp) > 1e-6:
        raise RuntimeError(
            f"Length penalty mismatch: expected {resolved_lp}, got {payload['length_penalty']}"
        )
    print(
        f"[DONE] bleu={payload['bleu']:.2f} | BP={payload['metrics']['brevity_penalty']:.4f} | "
        f"length_ratio={payload['metrics']['length_ratio']:.4f} | "
        f"{payload['elapsed_sec']:.2f}s ({payload['sentences_per_sec']:.2f} sent/s)",
        flush=True,
    )
    return payload, f"fresh:{cache_path}"


def _compute_rich_buckets(translations: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute SacreBLEU, chrF2++, BP, length_ratio, sys_len, and ref_len per length bucket."""
    grouped: dict[str, tuple[list[str], list[str]]] = {b: ([], []) for b in BUCKET_ORDER}
    for row in translations:
        n_words = len(str(row["src"]).split())
        if n_words <= 10:
            bucket = "1-10"
        elif n_words <= 20:
            bucket = "11-20"
        elif n_words <= 35:
            bucket = "21-35"
        else:
            bucket = ">35"
        grouped[bucket][0].append(str(row["prediction"]))
        grouped[bucket][1].append(str(row["reference"]))

    chrf_metric = sacrebleu.CHRF(word_order=2)
    total = len(translations)
    out: dict[str, dict[str, Any]] = {}
    for bucket in BUCKET_ORDER:
        preds, refs = grouped[bucket]
        if not preds:
            out[bucket] = {
                "num_sentences": 0,
                "ratio": 0.0,
                "bleu": None,
                "bleu_exact": None,
                "chrf2pp": None,
                "precisions": None,
                "brevity_penalty": None,
                "length_ratio": None,
                "sys_len": 0,
                "ref_len": 0,
            }
            continue
        b_metrics = compute_corpus_bleu(preds, refs, tokenize=DEFAULT_TOKENIZE)
        b_chrf = round(float(chrf_metric.corpus_score(preds, [refs]).score), 2)
        out[bucket] = {
            "num_sentences": len(preds),
            "ratio": round(len(preds) / max(total, 1), 4),
            "bleu": b_metrics["bleu"],
            "bleu_exact": round(float(b_metrics["bleu_exact"]), 4),
            "chrf2pp": b_chrf,
            "precisions": b_metrics["precisions"],
            "brevity_penalty": b_metrics["brevity_penalty"],
            "length_ratio": b_metrics["length_ratio"],
            "sys_len": b_metrics["sys_len"],
            "ref_len": b_metrics["ref_len"],
        }
    return out


def _summarize_eval(payload: dict[str, Any], source_tag: str) -> dict[str, Any]:
    """Extract corpus + bucket metrics including length_ratio and chrF2++."""
    translations = payload["translations"]
    preds = [str(r["prediction"]) for r in translations]
    refs = [str(r["reference"]) for r in translations]
    chrf_metric = sacrebleu.CHRF(word_order=2)
    chrf_score = round(float(chrf_metric.corpus_score(preds, [refs]).score), 2)
    metrics = payload["metrics"]
    num_sentences = int(payload["num_sentences"])
    elapsed_sec = float(payload["elapsed_sec"])
    sps = float(payload["sentences_per_sec"])

    return {
        "source": source_tag,
        "checkpoint": str(payload.get("checkpoint", "")),
        "checkpoint_epoch": int(payload.get("checkpoint_epoch", 0)),
        "split": str(payload["split"]),
        "strategy": str(payload["strategy"]),
        "beam_size": int(payload["beam_size"]),
        "length_penalty": float(payload["length_penalty"]),
        "num_sentences": num_sentences,
        "bleu": round(float(metrics["bleu"]), 2),
        "bleu_exact": round(float(metrics["bleu_exact"]), 4),
        "chrf2pp": chrf_score,
        "precisions": [float(p) for p in metrics["precisions"]],
        "brevity_penalty": float(metrics["brevity_penalty"]),
        "length_ratio": float(metrics["length_ratio"]),
        "sys_len": int(metrics["sys_len"]),
        "ref_len": int(metrics["ref_len"]),
        "elapsed_sec": round(elapsed_sec, 2),
        "sentences_per_sec": round(sps, 2),
        "ms_per_sentence": round(1000.0 * elapsed_sec / max(num_sentences, 1), 2),
        "length_buckets": _compute_rich_buckets(translations),
    }


def _paired_bootstrap_compare(
    *,
    label: str,
    base_name: str,
    base_payload: dict[str, Any],
    cand_name: str,
    cand_payload: dict[str, Any],
    n_bootstrap: int,
) -> dict[str, Any]:
    """Run SacreBLEU Paired Bootstrap Resampling on BLEU & chrF2++."""
    base_preds = [str(r["prediction"]) for r in base_payload["translations"]]
    cand_preds = [str(r["prediction"]) for r in cand_payload["translations"]]
    refs = [str(r["reference"]) for r in base_payload["translations"]]
    cand_refs = [str(r["reference"]) for r in cand_payload["translations"]]
    if len(base_preds) != len(cand_preds) or refs != cand_refs:
        raise ValueError(f"Mismatched references in bootstrap comparison {label}")

    bleu_metric = sacrebleu.BLEU()
    chrf_metric = sacrebleu.CHRF(word_order=2)
    paired = PairedTest(
        named_systems=[(base_name, base_preds), (cand_name, cand_preds)],
        metrics={"BLEU": bleu_metric, "chrF2++": chrf_metric},
        references=[refs],
        test_type="bs",
        n_samples=int(n_bootstrap),
        n_jobs=1,
    )
    _, sig_res = paired()
    bleu_b, bleu_c = sig_res["BLEU"]
    chrf_b, chrf_c = sig_res["chrF2++"]

    diff_sentences = sum(1 for a, b in zip(base_preds, cand_preds) if a != b)
    return {
        "label": label,
        "split": str(cand_payload["split"]),
        "n_bootstrap": int(n_bootstrap),
        "num_sentences": len(refs),
        "changed_sentences": int(diff_sentences),
        "base": base_name,
        "candidate": cand_name,
        "bleu": {
            "base_score": round(float(bleu_b.score), 2),
            "base_mean": round(float(bleu_b.mean), 2),
            "base_ci95": round(float(bleu_b.ci), 2),
            "cand_score": round(float(bleu_c.score), 2),
            "cand_mean": round(float(bleu_c.mean), 2),
            "cand_ci95": round(float(bleu_c.ci), 2),
            "delta": round(float(bleu_c.score) - float(bleu_b.score), 2),
            "p_value": round(float(bleu_c.p_value), 4),
            "significant_005": bool(float(bleu_c.p_value) < 0.05),
            "significant_001": bool(float(bleu_c.p_value) < 0.01),
        },
        "chrf2pp": {
            "base_score": round(float(chrf_b.score), 2),
            "cand_score": round(float(chrf_c.score), 2),
            "delta": round(float(chrf_c.score) - float(chrf_b.score), 2),
            "p_value": round(float(chrf_c.p_value), 4),
            "significant_005": bool(float(chrf_c.p_value) < 0.05),
            "significant_001": bool(float(chrf_c.p_value) < 0.01),
        },
    }


def _select_qualitative_examples(
    *,
    greedy_payload: dict[str, Any],
    a0_payload: dict[str, Any],
    default_payload: dict[str, Any],
    best_payload: dict[str, Any],
    a12_payload: dict[str, Any],
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    """Extract informative long/medium sentences showing truncation & length normalization behavior."""
    candidates: list[tuple[int, dict[str, Any]]] = []
    n = len(default_payload["translations"])
    for idx in range(n):
        src = str(default_payload["translations"][idx]["src"])
        ref = str(default_payload["translations"][idx]["reference"])
        p_g = str(greedy_payload["translations"][idx]["prediction"])
        p_a0 = str(a0_payload["translations"][idx]["prediction"])
        p_def = str(default_payload["translations"][idx]["prediction"])
        p_best = str(best_payload["translations"][idx]["prediction"])
        p_a12 = str(a12_payload["translations"][idx]["prediction"])

        len_ref = len(ref.split())
        len_a0 = len(p_a0.split())
        len_def = len(p_def.split())
        len_best = len(p_best.split())
        len_a12 = len(p_a12.split())
        src_words = len(src.split())

        if src_words < 18 or len_ref < 20:
            continue
        # Prioritize sentences where alpha=0.0 truncates substantially while best/1.2 extends length
        gap = (len_a12 - len_a0) + (len_best - len_a0)
        if p_a0 != p_best or p_g != p_best or gap >= 4:
            candidates.append(
                (
                    gap * 2 + (3 if p_a0 != p_best else 0) + (2 if p_g != p_best else 0),
                    {
                        "index": idx,
                        "src_words": src_words,
                        "ref_words": len_ref,
                        "src": src,
                        "reference": ref,
                        "greedy": {"words": len(p_g.split()), "text": p_g},
                        "beam_k4_a0.0": {"words": len_a0, "text": p_a0},
                        "beam_k4_a0.6": {"words": len_def, "text": p_def},
                        "beam_best_val": {
                            "k": int(best_payload["beam_size"]),
                            "alpha": float(best_payload["length_penalty"]),
                            "words": len_best,
                            "text": p_best,
                        },
                        "beam_k4_a1.2": {"words": len_a12, "text": p_a12},
                    },
                )
            )
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:max_examples]]


def generate_decoding_plots(summary: dict[str, Any], output_dir: Path) -> dict[str, str]:
    """Generate 2-panel ACL publication figure (`decoding_sweep.pdf` & `_preview.png`)."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    c_bleu = "#0072B2"
    c_speed = "#D55E00"
    c_bp = "#009E73"
    c_ratio = "#CC79A7"

    sweep1 = summary["sweep1_beam_size"]
    sweep2 = summary["sweep2_length_penalty"]
    speed_check = summary["speed_stability_check"]

    ks = [int(row["beam_size"]) for row in sweep1]
    s1_bleus = [float(row["bleu"]) for row in sweep1]
    s1_speeds = [
        float(speed_check["panel_a_speeds_by_k"][str(int(row["beam_size"]))])
        for row in sweep1
    ]

    alphas = [float(row["length_penalty"]) for row in sweep2]
    s2_bleus = [float(row["bleu"]) for row in sweep2]
    s2_bps = [float(row["brevity_penalty"]) for row in sweep2]
    s2_ratios = [float(row["length_ratio"]) for row in sweep2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), dpi=300)

    # ---- Panel (a): beam_size vs Val SacreBLEU & Inference Speed ----
    x1 = list(range(len(ks)))
    l1 = ax1.plot(
        x1,
        s1_bleus,
        color=c_bleu,
        marker="o",
        markersize=5.2,
        linewidth=1.6,
        label="Val SacreBLEU",
        zorder=4,
    )
    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        x1,
        s1_speeds,
        color=c_speed,
        marker="s",
        markersize=4.8,
        linewidth=1.4,
        linestyle="--",
        label="Speed (sent/s, log)",
        zorder=3,
    )
    ax1_r.set_yscale("log")

    b1_min, b1_max = min(s1_bleus), max(s1_bleus)
    b1_pad = max(0.35, (b1_max - b1_min) * 0.45)
    ax1.set_ylim(b1_min - b1_pad * 0.9, b1_max + b1_pad * 1.15)
    sp_min, sp_max = min(s1_speeds), max(s1_speeds)
    ax1_r.set_ylim(max(1.0, sp_min * 0.55), sp_max * 2.2)

    for idx, (xv, bv, sv) in enumerate(zip(x1, s1_bleus, s1_speeds)):
        b_off = (8, 7) if idx == 0 else ((-6, 8) if idx == len(x1) - 1 else (0, 8))
        ax1.annotate(
            f"{bv:.2f}",
            xy=(xv, bv),
            xytext=b_off,
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=c_bleu,
        )
        if idx == 0:
            s_off, s_ha, s_va = (8, 2), "left", "center"
        elif idx == 1:
            s_off, s_ha, s_va = (8, -6), "left", "top"
        else:
            s_off, s_ha, s_va = (0, -11), "center", "top"
        ax1_r.annotate(
            f"{sv:.1f}/s",
            xy=(xv, sv),
            xytext=s_off,
            textcoords="offset points",
            ha=s_ha,
            va=s_va,
            fontsize=6.9,
            color=c_speed,
        )

    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"k = {k}" for k in ks])
    ax1.set_xlabel("Beam Size $k$ (fixed $\\alpha = 0.6$)")
    ax1.set_ylabel("Val SacreBLEU", color=c_bleu)
    ax1.tick_params(axis="y", colors=c_bleu)
    ax1_r.set_ylabel("Speed (sentences/sec)", color=c_speed)
    ax1_r.tick_params(axis="y", colors=c_speed)
    ax1.set_title("(a) Beam Size: Quality vs. Speed", pad=22)
    ax1.grid(True, linestyle="--", linewidth=0.45, alpha=0.4, color="#BDBDBD")
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)

    h1, lbl1 = ax1.get_legend_handles_labels()
    h1r, lbl1r = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h1r,
        lbl1 + lbl1r,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    # ---- Panel (b): length_penalty vs Val BLEU & BP vs length_ratio ----
    x2 = list(range(len(alphas)))
    ax2.plot(
        x2,
        s2_bleus,
        color=c_bleu,
        marker="o",
        markersize=5.2,
        linewidth=1.6,
        label="Val SacreBLEU",
        zorder=5,
    )
    ax2_r = ax2.twinx()
    ax2_r.axhline(1.0, color="#666666", linestyle=":", linewidth=0.9, zorder=1)
    ax2_r.plot(
        x2,
        s2_bps,
        color=c_bp,
        marker="^",
        markersize=4.8,
        linewidth=1.3,
        linestyle="--",
        label="Brevity Penalty (BP)",
        zorder=3,
    )
    ax2_r.plot(
        x2,
        s2_ratios,
        color=c_ratio,
        marker="D",
        markersize=4.2,
        linewidth=1.3,
        linestyle="-.",
        label="Length Ratio (sys/ref)",
        zorder=4,
    )

    b2_min, b2_max = min(s2_bleus), max(s2_bleus)
    b2_pad = max(0.35, (b2_max - b2_min) * 0.60)
    # Keep BLEU curve cleanly above BP/LR curves to avoid label collision at alpha=0.0
    ax2.set_ylim(b2_min - b2_pad * 1.15, b2_max + b2_pad * 0.65)
    r_min = min(min(s2_bps), min(s2_ratios))
    r_max = max(max(s2_bps), max(s2_ratios), 1.0)
    ax2_r.set_ylim(max(0.70, r_min - 0.022), r_max + 0.042)

    for idx, (xv, bv, bpv, rtv) in enumerate(zip(x2, s2_bleus, s2_bps, s2_ratios)):
        ax2.annotate(
            f"{bv:.2f}",
            xy=(xv, bv),
            xytext=(8 if idx == 0 else (-6 if idx == len(x2) - 1 else 0), 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=c_bleu,
        )
        if abs(rtv - bpv) < 0.012:
            ax2_r.annotate(
                f"{rtv:.3f}",
                xy=(xv, rtv),
                xytext=(0, -11),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.5,
                color="#444444",
            )
        else:
            ax2_r.annotate(
                f"LR={rtv:.3f}",
                xy=(xv, rtv),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=c_ratio,
            )
            ax2_r.annotate(
                f"BP={bpv:.3f}",
                xy=(xv, bpv),
                xytext=(0, -11),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.4,
                color=c_bp,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax2.set_xlabel("Length Penalty $\\alpha$ (fixed $k = 4$)")
    ax2.set_ylabel("Val SacreBLEU", color=c_bleu)
    ax2.tick_params(axis="y", colors=c_bleu)
    ax2_r.set_ylabel("BP / Length Ratio (sys/ref)", color="#444444")
    ax2.set_title("(b) Length Penalty: Quality, BP & Verbosity", pad=22)
    ax2.grid(True, linestyle="--", linewidth=0.45, alpha=0.4, color="#BDBDBD")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    h2, lbl2 = ax2.get_legend_handles_labels()
    h2r, lbl2r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h2 + h2r,
        lbl2 + lbl2r,
        loc="upper center",
        bbox_to_anchor=(0.47, 1.15),
        ncol=3,
        frameon=False,
        columnspacing=0.65,
        handletextpad=0.25,
        fontsize=6.4,
    )

    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.075, right=0.925, wspace=0.44)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "decoding_sweep.pdf"
    png_path = output_dir / "decoding_sweep_preview.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return {"pdf": str(pdf_path), "preview_png": str(png_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4 Ablation #4: Beam Search decoding sweep (beam_size & length_penalty)"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--baseline-eval-dir", type=Path, default=DEFAULT_BASELINE_EVAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--speed-drift-threshold", type=float, default=0.05)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    summary_path = args.output_dir / "ablation_decoding_summary.json"

    if args.plot_only:
        if not summary_path.exists():
            raise FileNotFoundError(f"Summary JSON not found: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        paths = generate_decoding_plots(summary, args.output_dir)
        print(f"[PLOT-ONLY] Re-generated plots: {paths}", flush=True)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available() and args.device != "cpu"
        else "CPU"
    )
    print(f"=== Phase 4 Ablation #4: Beam Search Sweep ({gpu_name}) ===", flush=True)

    # ------------------------------------------------------------------
    # Sweep 1: beam_size k in {1, 2, 4, 6}, fixed alpha = 0.6 on val
    # ------------------------------------------------------------------
    print("\n--- Sweep 1: beam_size in {1, 2, 4, 6} (val, alpha=0.6) ---", flush=True)
    sweep1_payloads: dict[int, dict[str, Any]] = {}
    sweep1_summaries: list[dict[str, Any]] = []

    for k in BEAM_SIZES:
        if k == 1:
            payload, tag = _load_or_run_eval(
                cache_path=args.output_dir / "val_greedy_k1.json",
                checkpoint=args.checkpoint,
                config=args.config,
                split="val",
                strategy="greedy",
                beam_size=1,
                length_penalty=0.0,
                device=args.device,
                max_batches=args.max_batches,
                force=args.force,
                baseline_fallback_path=args.baseline_eval_dir / "eval_val_greedy.json",
            )
        else:
            fallback = (
                args.baseline_eval_dir / "eval_val_beam.json" if k == 4 else None
            )
            payload, tag = _load_or_run_eval(
                cache_path=args.output_dir / f"val_beam_k{k}_a0.6.json",
                checkpoint=args.checkpoint,
                config=args.config,
                split="val",
                strategy="beam",
                beam_size=k,
                length_penalty=0.6,
                device=args.device,
                max_batches=args.max_batches,
                force=args.force,
                baseline_fallback_path=fallback,
            )
        sweep1_payloads[k] = payload
        sweep1_summaries.append(_summarize_eval(payload, tag))

    best_s1 = max(
        sweep1_summaries,
        key=lambda r: (r["bleu_exact"], r["chrf2pp"], -r["beam_size"]),
    )
    k_star = int(best_s1["beam_size"])
    print(
        f"[SWEEP 1 WINNER] k* = {k_star} (val_bleu={best_s1['bleu']:.2f}, "
        f"exact={best_s1['bleu_exact']:.4f}, chrf2++={best_s1['chrf2pp']:.2f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Sweep 2: length_penalty alpha in {0.0, 0.6, 0.8, 1.0, 1.2}, k = 4 on val
    # ------------------------------------------------------------------
    print("\n--- Sweep 2: length_penalty in {0.0, 0.6, 0.8, 1.0, 1.2} (val, k=4) ---", flush=True)
    sweep2_payloads: dict[float, dict[str, Any]] = {}
    sweep2_summaries: list[dict[str, Any]] = []

    for alpha in LENGTH_PENALTIES:
        if abs(alpha - 0.6) < 1e-9:
            payload = sweep1_payloads[4]
            tag = next(r["source"] for r in sweep1_summaries if r["beam_size"] == 4)
        else:
            payload, tag = _load_or_run_eval(
                cache_path=args.output_dir / f"val_beam_k4_a{_alpha_tag(alpha)}.json",
                checkpoint=args.checkpoint,
                config=args.config,
                split="val",
                strategy="beam",
                beam_size=4,
                length_penalty=alpha,
                device=args.device,
                max_batches=args.max_batches,
                force=args.force,
                baseline_fallback_path=None,
            )
        sweep2_payloads[alpha] = payload
        sweep2_summaries.append(_summarize_eval(payload, tag))

    # Rule 1 verification: alpha=0.0 must be preserved as 0.0 and verified against alpha=0.6
    a0_payload = sweep2_payloads[0.0]
    a06_payload = sweep2_payloads[0.6]
    assert abs(float(a0_payload["length_penalty"])) < 1e-9, (
        f"Expected alpha=0.0, got {a0_payload['length_penalty']}"
    )
    a0_preds = [str(r["prediction"]) for r in a0_payload["translations"]]
    a06_preds = [str(r["prediction"]) for r in a06_payload["translations"]]
    a0_vs_a06_changed = sum(1 for x, y in zip(a0_preds, a06_preds) if x != y)
    print(
        f"[ALPHA=0.0 AUDIT] recorded_lp={a0_payload['length_penalty']} | "
        f"sys_len(a=0.0)={a0_payload['metrics']['sys_len']} vs sys_len(a=0.6)={a06_payload['metrics']['sys_len']} | "
        f"changed_sentences={a0_vs_a06_changed}/{len(a0_preds)}",
        flush=True,
    )

    best_s2 = max(
        sweep2_summaries,
        key=lambda r: (
            r["bleu_exact"],
            r["chrf2pp"],
            -abs(float(r["length_penalty"]) - 0.6),
        ),
    )
    alpha_star = float(best_s2["length_penalty"])
    print(
        f"[SWEEP 2 WINNER] alpha* = {alpha_star} (val_bleu={best_s2['bleu']:.2f}, "
        f"exact={best_s2['bleu_exact']:.4f}, BP={best_s2['brevity_penalty']:.4f}, "
        f"length_ratio={best_s2['length_ratio']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Rule 4: Cross-session GPU speed stability check
    # ------------------------------------------------------------------
    new_k4_runs = [
        r for r in sweep2_summaries if abs(float(r["length_penalty"]) - 0.6) > 1e-6
    ]
    new_k4_sps_vals = [float(r["sentences_per_sec"]) for r in new_k4_runs]
    mean_new_k4_sps = sum(new_k4_sps_vals) / max(len(new_k4_sps_vals), 1)
    old_k4_summary = next(r for r in sweep1_summaries if r["beam_size"] == 4)
    old_k4_sps = float(old_k4_summary["sentences_per_sec"])
    rel_drift = abs(mean_new_k4_sps - old_k4_sps) / max(old_k4_sps, 1e-6)
    drift_triggered = rel_drift > float(args.speed_drift_threshold)

    speedcheck_summary: dict[str, Any] | None = None
    k1_hist_sps = float(next(r for r in sweep1_summaries if r["beam_size"] == 1)["sentences_per_sec"])
    k2_sps = float(next(r for r in sweep1_summaries if r["beam_size"] == 2)["sentences_per_sec"])
    k6_sps = float(next(r for r in sweep1_summaries if r["beam_size"] == 6)["sentences_per_sec"])

    if drift_triggered:
        print(
            f"[SPEED CHECK] Detected drift {rel_drift * 100:.2f}% > {args.speed_drift_threshold * 100:.1f}% "
            f"(new_k4_mean={mean_new_k4_sps:.2f} vs historical_k4={old_k4_sps:.2f} sent/s). "
            "Re-running val Greedy (k=1) for same-session Panel (a) alignment...",
            flush=True,
        )
        k1_sc_payload, k1_sc_tag = _load_or_run_eval(
            cache_path=args.output_dir / "val_greedy_k1_speedcheck.json",
            checkpoint=args.checkpoint,
            config=args.config,
            split="val",
            strategy="greedy",
            beam_size=1,
            length_penalty=0.0,
            device=args.device,
            max_batches=args.max_batches,
            force=True,
            baseline_fallback_path=None,
        )
        speedcheck_summary = _summarize_eval(k1_sc_payload, k1_sc_tag)
        panel_a_speeds = {
            "1": speedcheck_summary["sentences_per_sec"],
            "2": round(k2_sps, 2),
            "4": round(mean_new_k4_sps, 2),
            "6": round(k6_sps, 2),
        }
    else:
        print(
            f"[SPEED CHECK] Within threshold ({rel_drift * 100:.2f}% <= {args.speed_drift_threshold * 100:.1f}%): "
            f"new_k4_mean={mean_new_k4_sps:.2f} vs old_k4={old_k4_sps:.2f} sent/s.",
            flush=True,
        )
        panel_a_speeds = {
            "1": round(k1_hist_sps, 2),
            "2": round(k2_sps, 2),
            "4": round(old_k4_sps, 2),
            "6": round(k6_sps, 2),
        }

    speed_stability_check = {
        "threshold_rel": float(args.speed_drift_threshold),
        "historical_k4_sps": round(old_k4_sps, 2),
        "new_session_k4_sps_samples": [round(v, 2) for v in new_k4_sps_vals],
        "new_session_k4_sps_mean": round(mean_new_k4_sps, 2),
        "new_session_k4_sps_min": round(min(new_k4_sps_vals), 2),
        "new_session_k4_sps_max": round(max(new_k4_sps_vals), 2),
        "relative_drift": round(rel_drift, 4),
        "drift_triggered_greedy_rerun": bool(drift_triggered),
        "greedy_speedcheck": speedcheck_summary,
        "panel_a_speeds_by_k": panel_a_speeds,
    }

    # ------------------------------------------------------------------
    # Rule 2: Joint verification on val if BOTH k* != 4 and alpha* != 0.6
    # ------------------------------------------------------------------
    joint_triggered = (k_star != 4) and (abs(alpha_star - 0.6) > 1e-6)
    joint_summary: dict[str, Any] | None = None
    all_val_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (sweep1_payloads[r["beam_size"]], r) for r in sweep1_summaries
    ] + [
        (sweep2_payloads[r["length_penalty"]], r)
        for r in sweep2_summaries
        if abs(float(r["length_penalty"]) - 0.6) > 1e-6
    ]

    if joint_triggered:
        print(
            f"\n--- Joint Val Verification: (k*={k_star}, alpha*={alpha_star:.1f}) ---",
            flush=True,
        )
        joint_payload, joint_tag = _load_or_run_eval(
            cache_path=args.output_dir / f"val_beam_k{k_star}_a{_alpha_tag(alpha_star)}.json",
            checkpoint=args.checkpoint,
            config=args.config,
            split="val",
            strategy="beam",
            beam_size=k_star,
            length_penalty=alpha_star,
            device=args.device,
            max_batches=args.max_batches,
            force=args.force,
            baseline_fallback_path=None,
        )
        joint_summary = _summarize_eval(joint_payload, joint_tag)
        all_val_candidates.append((joint_payload, joint_summary))
    else:
        print(
            f"\n[JOINT CHECK] Skipped extra val run (k*={k_star}, alpha*={alpha_star:.1f} -> <=1 axis shifted).",
            flush=True,
        )

    best_val_payload, best_val_summary = max(
        all_val_candidates,
        key=lambda item: (
            item[1]["bleu_exact"],
            item[1]["chrf2pp"],
            -item[1]["beam_size"],
            -abs(float(item[1]["length_penalty"]) - 0.6),
        ),
    )
    k_best = int(best_val_summary["beam_size"])
    alpha_best = float(best_val_summary["length_penalty"])
    print(
        f"[OVERALL VAL BEST] (k={k_best}, alpha={alpha_best:.1f}) -> "
        f"val_bleu={best_val_summary['bleu']:.2f} (exact={best_val_summary['bleu_exact']:.4f}), "
        f"BP={best_val_summary['brevity_penalty']:.4f}, LR={best_val_summary['length_ratio']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Single Confirmation on test (tst2013)
    # ------------------------------------------------------------------
    print("\n--- Test Confirmation (tst2013) ---", flush=True)
    test_greedy_payload, test_greedy_tag = _load_or_run_eval(
        cache_path=args.output_dir / "test_greedy_k1.json",
        checkpoint=args.checkpoint,
        config=args.config,
        split="test",
        strategy="greedy",
        beam_size=1,
        length_penalty=0.0,
        device=args.device,
        max_batches=args.max_batches,
        force=args.force,
        baseline_fallback_path=args.baseline_eval_dir / "eval_test_greedy.json",
    )
    test_default_payload, test_default_tag = _load_or_run_eval(
        cache_path=args.output_dir / "test_beam_k4_a0.6.json",
        checkpoint=args.checkpoint,
        config=args.config,
        split="test",
        strategy="beam",
        beam_size=4,
        length_penalty=0.6,
        device=args.device,
        max_batches=args.max_batches,
        force=args.force,
        baseline_fallback_path=args.baseline_eval_dir / "eval_test_beam.json",
    )

    test_runs: list[dict[str, Any]] = [
        _summarize_eval(test_greedy_payload, test_greedy_tag),
        _summarize_eval(test_default_payload, test_default_tag),
    ]

    if (k_best == 4) and (abs(alpha_best - 0.6) < 1e-6):
        test_best_payload = test_default_payload
        print(
            "[TEST] Best val config IS default (k=4, alpha=0.6) -> reusing baseline test_beam.",
            flush=True,
        )
    else:
        est_note = "~12-15 min" if k_best >= 6 else "~9 min"
        print(
            f"[TEST] Running single confirmation for (k={k_best}, alpha={alpha_best:.1f}) "
            f"({est_note} on RTX 4060)...",
            flush=True,
        )
        test_best_payload, test_best_tag = _load_or_run_eval(
            cache_path=args.output_dir / f"test_beam_k{k_best}_a{_alpha_tag(alpha_best)}.json",
            checkpoint=args.checkpoint,
            config=args.config,
            split="test",
            strategy="beam",
            beam_size=k_best,
            length_penalty=alpha_best,
            device=args.device,
            max_batches=args.max_batches,
            force=args.force,
            baseline_fallback_path=None,
        )
        test_runs.append(_summarize_eval(test_best_payload, test_best_tag))

    # ------------------------------------------------------------------
    # Paired Bootstrap Resampling (N=1000)
    # ------------------------------------------------------------------
    print(f"\n--- Running Paired Bootstrap (N={args.n_bootstrap}) ---", flush=True)
    bootstrap_val: dict[str, Any] = {
        "k4_a06_vs_greedy": _paired_bootstrap_compare(
            label="val: beam(k=4, a=0.6) vs greedy(k=1)",
            base_name="greedy_k1",
            base_payload=sweep1_payloads[1],
            cand_name="beam_k4_a0.6",
            cand_payload=sweep1_payloads[4],
            n_bootstrap=args.n_bootstrap,
        ),
        "k6_vs_k4_a06": _paired_bootstrap_compare(
            label="val: beam(k=6, a=0.6) vs beam(k=4, a=0.6)",
            base_name="beam_k4_a0.6",
            base_payload=sweep1_payloads[4],
            cand_name="beam_k6_a0.6",
            cand_payload=sweep1_payloads[6],
            n_bootstrap=args.n_bootstrap,
        ),
        "a06_vs_a00_k4": _paired_bootstrap_compare(
            label="val: beam(k=4, a=0.6) vs beam(k=4, a=0.0)",
            base_name="beam_k4_a0.0",
            base_payload=sweep2_payloads[0.0],
            cand_name="beam_k4_a0.6",
            cand_payload=sweep2_payloads[0.6],
            n_bootstrap=args.n_bootstrap,
        ),
    }
    if abs(alpha_star - 0.6) > 1e-6:
        bootstrap_val["astar_vs_a06_k4"] = _paired_bootstrap_compare(
            label=f"val: beam(k=4, a={alpha_star:.1f}) vs beam(k=4, a=0.6)",
            base_name="beam_k4_a0.6",
            base_payload=sweep2_payloads[0.6],
            cand_name=f"beam_k4_a{alpha_star:.1f}",
            cand_payload=sweep2_payloads[alpha_star],
            n_bootstrap=args.n_bootstrap,
        )
    if (k_best != 4) or (abs(alpha_best - 0.6) > 1e-6):
        bootstrap_val["best_vs_default"] = _paired_bootstrap_compare(
            label=f"val: beam(k={k_best}, a={alpha_best:.1f}) vs beam(k=4, a=0.6)",
            base_name="beam_k4_a0.6",
            base_payload=sweep2_payloads[0.6],
            cand_name=f"beam_k{k_best}_a{alpha_best:.1f}",
            cand_payload=best_val_payload,
            n_bootstrap=args.n_bootstrap,
        )

    bootstrap_test: dict[str, Any] = {
        "default_vs_greedy": _paired_bootstrap_compare(
            label="test: beam(k=4, a=0.6) vs greedy(k=1)",
            base_name="greedy_k1",
            base_payload=test_greedy_payload,
            cand_name="beam_k4_a0.6",
            cand_payload=test_default_payload,
            n_bootstrap=args.n_bootstrap,
        ),
    }
    if (k_best != 4) or (abs(alpha_best - 0.6) > 1e-6):
        bootstrap_test["best_vs_greedy"] = _paired_bootstrap_compare(
            label=f"test: beam(k={k_best}, a={alpha_best:.1f}) vs greedy(k=1)",
            base_name="greedy_k1",
            base_payload=test_greedy_payload,
            cand_name=f"beam_k{k_best}_a{alpha_best:.1f}",
            cand_payload=test_best_payload,
            n_bootstrap=args.n_bootstrap,
        )
        bootstrap_test["best_vs_default"] = _paired_bootstrap_compare(
            label=f"test: beam(k={k_best}, a={alpha_best:.1f}) vs beam(k=4, a=0.6)",
            base_name="beam_k4_a0.6",
            base_payload=test_default_payload,
            cand_name=f"beam_k{k_best}_a{alpha_best:.1f}",
            cand_payload=test_best_payload,
            n_bootstrap=args.n_bootstrap,
        )

    qualitative_val = _select_qualitative_examples(
        greedy_payload=sweep1_payloads[1],
        a0_payload=sweep2_payloads[0.0],
        default_payload=sweep2_payloads[0.6],
        best_payload=best_val_payload,
        a12_payload=sweep2_payloads[1.2],
        max_examples=5,
    )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "hardware": gpu_name,
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "max_batches": args.max_batches,
        "alpha_zero_audit": {
            "recorded_length_penalty": float(a0_payload["length_penalty"]),
            "sys_len_alpha_0_0": int(a0_payload["metrics"]["sys_len"]),
            "sys_len_alpha_0_6": int(a06_payload["metrics"]["sys_len"]),
            "changed_sentences_vs_a0_6": int(a0_vs_a06_changed),
            "total_sentences": len(a0_preds),
        },
        "sweep1_beam_size": sweep1_summaries,
        "sweep2_length_penalty": sweep2_summaries,
        "selection": {
            "sweep1_k_star": k_star,
            "sweep2_alpha_star": alpha_star,
            "joint_verification_triggered": bool(joint_triggered),
            "joint_val_run": joint_summary,
            "overall_val_best": {
                "beam_size": k_best,
                "length_penalty": alpha_best,
                "summary": best_val_summary,
            },
        },
        "speed_stability_check": speed_stability_check,
        "test_confirmation": test_runs,
        "paired_bootstrap": {
            "val": bootstrap_val,
            "test": bootstrap_test,
        },
        "qualitative_examples_val": qualitative_val,
    }

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_paths = generate_decoding_plots(summary, args.output_dir)
    summary["plots"] = plot_paths
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\n[COMPLETE] Summary saved -> {summary_path}", flush=True)
    print(f"[COMPLETE] Plots saved   -> {plot_paths}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
