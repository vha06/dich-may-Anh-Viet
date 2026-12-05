"""Controlled comparison script for Seq2Seq Bi-LSTM (Luong Attention) vs. Transformer Pre-LN.

Compares translation quality (SacreBLEU, chrF2++, Paired Bootstrap statistical significance,
length-bucket SacreBLEU), model cost (unique parameters deduplicating tied weights, checkpoint
size, Peak VRAM), and controlled same-GPU training throughput alongside W&B run logs.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sacrebleu
from sacrebleu.significance import PairedTest
import torch
import torch.nn as nn

from scripts.evaluate import evaluate_checkpoint
from scripts.train import (
    build_model_from_config,
    build_optimizer_from_config,
    load_config,
    resolve_device,
    set_seed,
)
from src.data.dataset import build_dataloaders
from src.data.tokenizer import PAD_ID, load_tokenizer
from src.training import TranslationLoss, build_forward_adapter
from src.training.trainer import _resolve_amp_setup

BUCKET_ORDER = ("1-10", "11-20", "21-35", ">35")
SPLIT_STRATEGIES = (
    ("val", "greedy"),
    ("val", "beam"),
    ("test", "greedy"),
    ("test", "beam"),
)

DEFAULT_LSTM_CONFIG = Path("configs/baseline_lstm.yaml")
DEFAULT_LSTM_EVAL_DIR = Path("outputs/hung_baseline_lstm")
DEFAULT_LSTM_WANDB_CSV = Path("outputs/wandb_logs/hung_baseline_lstm.csv")

DEFAULT_TF_CONFIG = Path("configs/transformer_small_preln.yaml")
DEFAULT_TF_CKPT = Path("checkpoints/transformer_small_preln/best_model.pt")
DEFAULT_TF_EVAL_DIR = Path("outputs/transformer_small_preln")
DEFAULT_TF_WANDB_CSV = Path("outputs/wandb_logs/ha_transformer_small_preln.csv")

DEFAULT_OUTPUT_DIR = Path("outputs/comparison")


def resolve_default_lstm_checkpoint() -> Path:
    """Resolve Hung's baseline LSTM checkpoint path with standard fallback."""
    primary = Path("checkpoints/hung_baseline_lstm/baseline_lstm_best.pt")
    if primary.exists():
        return primary
    fallback = Path("checkpoints/baseline_lstm/baseline_lstm_best.pt")
    return fallback if fallback.exists() else primary


def count_model_parameters(
    model: nn.Module,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Count unique trainable parameters cleanly (never double-counting tied weights)."""
    # model.parameters() yields each unique Parameter tensor once even when weights are tied.
    unique_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unique_total = sum(p.numel() for p in model.parameters())
    state_dict_raw = sum(v.numel() for v in model.state_dict().values())
    tied_params = max(0, state_dict_raw - unique_total)

    ckpt_mb: float | None = None
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt_mb = round(checkpoint_path.stat().st_size / (1024 ** 2), 2)

    return {
        "unique_trainable_params": int(unique_trainable),
        "unique_total_params": int(unique_total),
        "unique_params_millions": round(unique_trainable / 1e6, 2),
        "state_dict_raw_params": int(state_dict_raw),
        "tied_params": int(tied_params),
        "checkpoint_size_mb": ckpt_mb,
    }


def inspect_model_footprint(
    cfg_path: Path,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Instantiate model on CPU to verify exact unique parameter count and checkpoint size."""
    cfg = load_config(cfg_path)
    model = build_model_from_config(cfg)
    stats = count_model_parameters(model, checkpoint_path=checkpoint_path)
    del model
    return {
        "experiment_name": str(cfg.get("experiment", {}).get("name", "unknown")),
        "arch": str(cfg.get("model", {}).get("arch", "unknown")),
        **stats,
    }


def _load_or_run_single_eval(
    eval_dir: Path,
    checkpoint_path: Path,
    config_path: Path,
    split: str,
    strategy: str,
    device: str,
    run_eval: bool,
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> dict[str, Any]:
    """Load pre-computed eval JSON or run checkpoint evaluation via scripts.evaluate."""
    json_path = eval_dir / f"eval_{split}_{strategy}.json"
    if not run_eval and json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Thieu ca file eval JSON ({json_path}) lan checkpoint ({checkpoint_path})."
        )

    eval_dir.mkdir(parents=True, exist_ok=True)
    return evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        split=split,
        strategy=strategy,
        beam_size=beam_size if strategy == "beam" else 1,
        length_penalty=length_penalty if strategy == "beam" else 0.0,
        device=device,
        output_path=json_path,
        config_path=config_path,
        compute_loss=True,
    )


def load_or_run_eval_suite(
    lstm_cfg: Path,
    lstm_ckpt: Path,
    lstm_eval_dir: Path,
    tf_cfg: Path,
    tf_ckpt: Path,
    tf_eval_dir: Path,
    device: str = "auto",
    run_eval: bool = False,
) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    """Load or regenerate all 8 evaluation JSONs (2 models x 2 splits x 2 strategies)."""
    suite: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        "lstm": {},
        "transformer": {},
    }
    for split, strategy in SPLIT_STRATEGIES:
        suite["lstm"][(split, strategy)] = _load_or_run_single_eval(
            eval_dir=lstm_eval_dir,
            checkpoint_path=lstm_ckpt,
            config_path=lstm_cfg,
            split=split,
            strategy=strategy,
            device=device,
            run_eval=run_eval,
        )
        suite["transformer"][(split, strategy)] = _load_or_run_single_eval(
            eval_dir=tf_eval_dir,
            checkpoint_path=tf_ckpt,
            config_path=tf_cfg,
            split=split,
            strategy=strategy,
            device=device,
            run_eval=run_eval,
        )
    return suite


def _summarize_model_eval(payload: dict[str, Any], chrf_score: float) -> dict[str, Any]:
    """Extract compact scalar and length-bucket metrics from an evaluate.py report."""
    num_sentences = int(payload["num_sentences"])
    elapsed_sec = float(payload["elapsed_sec"])
    sps = float(payload["sentences_per_sec"])
    metrics = payload.get("metrics", {})
    return {
        "checkpoint_epoch": int(payload.get("checkpoint_epoch", 0)),
        "bleu": round(float(payload["bleu"]), 2),
        "bleu_exact": round(float(metrics.get("bleu_exact", payload["bleu"])), 4),
        "chrf2pp": round(float(chrf_score), 2),
        "precisions": list(metrics.get("precisions", [])),
        "brevity_penalty": float(metrics.get("brevity_penalty", 0.0)),
        "length_ratio": float(metrics.get("length_ratio", 0.0)),
        "loss": payload.get("loss"),
        "ppl": payload.get("ppl"),
        "elapsed_sec": round(elapsed_sec, 2),
        "sentences_per_sec": round(sps, 2),
        "ms_per_sentence": round(1000.0 * elapsed_sec / max(num_sentences, 1), 2),
        "num_sentences": num_sentences,
        "length_buckets": payload.get("length_buckets", {}),
    }


def compute_quality_and_significance(
    eval_suite: dict[str, dict[tuple[str, str], dict[str, Any]]],
    n_bootstrap: int = 1000,
) -> dict[str, dict[str, Any]]:
    """Compute SacreBLEU, chrF2++, and Paired Bootstrap significance across all settings."""
    results_out: dict[str, dict[str, Any]] = {}
    bleu_metric = sacrebleu.BLEU()
    chrf_metric = sacrebleu.CHRF(word_order=2)

    for split, strategy in SPLIT_STRATEGIES:
        key = f"{split}_{strategy}"
        lstm_payload = eval_suite["lstm"][(split, strategy)]
        tf_payload = eval_suite["transformer"][(split, strategy)]

        lstm_preds = [row["prediction"] for row in lstm_payload["translations"]]
        tf_preds = [row["prediction"] for row in tf_payload["translations"]]
        refs = [row["reference"] for row in lstm_payload["translations"]]
        tf_refs = [row["reference"] for row in tf_payload["translations"]]
        if len(lstm_preds) != len(tf_preds) or refs != tf_refs:
            raise ValueError(
                f"Tap tham chieu khong khop o {key}: "
                f"LSTM={len(lstm_preds)} vs Transformer={len(tf_preds)}."
            )

        chrf_lstm = float(chrf_metric.corpus_score(lstm_preds, [refs]).score)
        chrf_tf = float(chrf_metric.corpus_score(tf_preds, [refs]).score)

        paired = PairedTest(
            named_systems=[
                ("seq2seq_lstm", lstm_preds),
                ("transformer_preln", tf_preds),
            ],
            metrics={"BLEU": bleu_metric, "chrF2++": chrf_metric},
            references=[refs],
            test_type="bs",
            n_samples=n_bootstrap,
            n_jobs=1,
        )
        _, sig_results = paired()
        bleu_base, bleu_cand = sig_results["BLEU"]
        chrf_base, chrf_cand = sig_results["chrF2++"]

        lstm_stats = _summarize_model_eval(lstm_payload, chrf_lstm)
        tf_stats = _summarize_model_eval(tf_payload, chrf_tf)

        results_out[key] = {
            "split": split,
            "strategy": strategy,
            "num_sentences": len(refs),
            "n_bootstrap": int(n_bootstrap),
            "lstm": lstm_stats,
            "transformer": tf_stats,
            "delta_bleu": round(tf_stats["bleu"] - lstm_stats["bleu"], 2),
            "delta_chrf2pp": round(tf_stats["chrf2pp"] - lstm_stats["chrf2pp"], 2),
            "significance": {
                "bleu": {
                    "lstm_mean": round(float(bleu_base.mean), 2),
                    "lstm_ci95": round(float(bleu_base.ci), 2),
                    "transformer_mean": round(float(bleu_cand.mean), 2),
                    "transformer_ci95": round(float(bleu_cand.ci), 2),
                    "p_value": round(float(bleu_cand.p_value), 4),
                    "significant_005": bool(float(bleu_cand.p_value) < 0.05),
                },
                "chrf2pp": {
                    "lstm_mean": round(float(chrf_base.mean), 2),
                    "lstm_ci95": round(float(chrf_base.ci), 2),
                    "transformer_mean": round(float(chrf_cand.mean), 2),
                    "transformer_ci95": round(float(chrf_cand.ci), 2),
                    "p_value": round(float(chrf_cand.p_value), 4),
                    "significant_005": bool(float(chrf_cand.p_value) < 0.05),
                },
            },
        }
    return results_out


def benchmark_training_step(
    cfg_path: Path,
    checkpoint_path: Path | None,
    device: torch.device,
    warmup_batches: int = 10,
    bench_batches: int = 120,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    amp_dtype_override: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark sync-free stratified training speed and Peak VRAM on a single GPU."""
    set_seed(seed)
    cfg = load_config(cfg_path)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    batch_size = int(batch_size_override or data_cfg.get("batch_size", 64))
    grad_accum = int(grad_accum_override or train_cfg.get("grad_accum_steps", 1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    tokenizer_dir = Path(data_cfg["tokenizer_dir"])
    tok_type = str(data_cfg.get("tokenizer_type", "bpe"))
    src_tok = load_tokenizer(tokenizer_dir / f"{tok_type}_en.json", tokenizer_type=tok_type)
    tgt_tok = load_tokenizer(tokenizer_dir / f"{tok_type}_vi.json", tokenizer_type=tok_type)

    loaders = build_dataloaders(
        processed_dir=data_cfg["processed_dir"],
        src_tokenizer=src_tok,
        tgt_tokenizer=tgt_tok,
        batch_size=batch_size,
        max_len=int(data_cfg.get("max_len", 128)),
        pre_tokenize=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        use_bucketing=bool(data_cfg.get("use_bucketing", True)),
    )
    all_batches = list(loaders["train"])
    batches_per_epoch = len(all_batches)
    if bench_batches > batches_per_epoch or warmup_batches > batches_per_epoch:
        raise ValueError(
            f"warmup ({warmup_batches}) hoac bench ({bench_batches}) vuot so batch/epoch ({batches_per_epoch})."
        )

    # Stratified quantile sampling across target sequence lengths avoids bucket skew
    # and ensures sample mean length matches full-epoch mean length without running 4,000+ steps.
    tgt_lens = np.array([int(b["tgt_input_ids"].shape[1]) for b in all_batches], dtype=np.int64)
    full_epoch_mean_tgt_len = round(float(tgt_lens.mean()), 2)
    order = np.argsort(tgt_lens, kind="stable")

    warm_idx = order[np.linspace(0, batches_per_epoch - 1, warmup_batches, dtype=int)].tolist()
    sample_idx = order[np.linspace(0, batches_per_epoch - 1, bench_batches, dtype=int)].tolist()
    random.Random(seed).shuffle(sample_idx)

    warmup_list = [all_batches[i] for i in warm_idx]
    sample_list = [all_batches[i] for i in sample_idx]
    sample_mean_tgt_len = round(float(tgt_lens[sample_idx].mean()), 2)

    # Pre-count tokens on CPU before timing so GPU loop has zero `.item()` stream stalls.
    total_sentences = sum(int(b["src_ids"].size(0)) for b in sample_list)
    total_src_tokens = sum(int((b["src_ids"] != PAD_ID).sum().item()) for b in sample_list)
    total_tgt_tokens = sum(int((b["tgt_output_ids"] != PAD_ID).sum().item()) for b in sample_list)

    model = build_model_from_config(cfg).to(device)
    param_stats = count_model_parameters(model, checkpoint_path=checkpoint_path)
    optimizer = build_optimizer_from_config(model, train_cfg)
    loss_fn = TranslationLoss(
        pad_id=PAD_ID,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.1)),
    )
    forward_fn = build_forward_adapter(model, pad_id=PAD_ID)
    resolved_amp_str = str(amp_dtype_override or train_cfg.get("amp_dtype", "auto"))
    amp_enabled, amp_dtype, use_scaler = _resolve_amp_setup(
        use_amp=bool(train_cfg.get("use_amp", True)),
        amp_dtype=resolved_amp_str,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    def _run_step(step_idx: int, total_steps: int, raw_batch: dict[str, torch.Tensor]) -> None:
        batch = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items()}
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            logits = forward_fn(model, batch, 1.0)
            loss, _ = loss_fn(logits, batch["tgt_output_ids"])
            scaled_loss = loss / grad_accum

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_boundary = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == total_steps)
        if is_boundary:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for w_idx, raw_batch in enumerate(warmup_list):
        _run_step(w_idx, warmup_batches, raw_batch)

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    for b_idx, raw_batch in enumerate(sample_list):
        _run_step(b_idx, bench_batches, raw_batch)

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    else:
        peak_alloc_mb = 0.0
        peak_reserved_mb = 0.0

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    sec_per_batch = elapsed / bench_batches
    est_sec_per_epoch = sec_per_batch * batches_per_epoch
    planned_epochs = int(train_cfg.get("epochs", 20))

    result = {
        "experiment_name": str(cfg.get("experiment", {}).get("name", "unknown")),
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "planned_epochs": planned_epochs,
        "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_enabled else "fp32",
        "warmup_batches": warmup_batches,
        "bench_batches": bench_batches,
        "batches_per_epoch": batches_per_epoch,
        "full_epoch_mean_tgt_len": full_epoch_mean_tgt_len,
        "sample_mean_tgt_len": sample_mean_tgt_len,
        "bench_elapsed_sec": round(elapsed, 2),
        "sec_per_batch": round(sec_per_batch, 4),
        "est_sec_per_epoch": round(est_sec_per_epoch, 2),
        "est_total_train_min": round(est_sec_per_epoch * planned_epochs / 60.0, 2),
        "sentences_per_sec": round(total_sentences / elapsed, 2),
        "tgt_tokens_per_sec": round(total_tgt_tokens / elapsed, 1),
        "total_tokens_per_sec": round((total_src_tokens + total_tgt_tokens) / elapsed, 1),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        **param_stats,
    }

    del model, optimizer, scaler, all_batches, sample_list, warmup_list, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def run_controlled_train_benchmarks(
    lstm_cfg: Path,
    lstm_ckpt: Path,
    tf_cfg: Path,
    tf_ckpt: Path,
    device: torch.device,
    warmup_batches: int = 10,
    bench_batches: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    """Run controlled same-GPU stratified training benchmarks under native AMP and matched batch=32."""
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    matched_batches = min(bench_batches, 80)

    # Hưng trained with torch.amp.autocast('cuda') defaulting to float16; Hà trained with bfloat16.
    native_lstm = benchmark_training_step(
        cfg_path=lstm_cfg,
        checkpoint_path=lstm_ckpt,
        device=device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="float16",
        seed=seed,
    )
    lstm_bf16_check = benchmark_training_step(
        cfg_path=lstm_cfg,
        checkpoint_path=lstm_ckpt,
        device=device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="bfloat16",
        seed=seed,
    )
    native_tf = benchmark_training_step(
        cfg_path=tf_cfg,
        checkpoint_path=tf_ckpt,
        device=device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="bfloat16",
        seed=seed,
    )
    matched_lstm = benchmark_training_step(
        cfg_path=lstm_cfg,
        checkpoint_path=lstm_ckpt,
        device=device,
        warmup_batches=warmup_batches,
        bench_batches=matched_batches,
        batch_size_override=32,
        grad_accum_override=1,
        amp_dtype_override="float16",
        seed=seed,
    )
    matched_tf = benchmark_training_step(
        cfg_path=tf_cfg,
        checkpoint_path=tf_ckpt,
        device=device,
        warmup_batches=warmup_batches,
        bench_batches=matched_batches,
        batch_size_override=32,
        grad_accum_override=1,
        amp_dtype_override="bfloat16",
        seed=seed,
    )

    return {
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "native_config": {
            "lstm": native_lstm,
            "transformer": native_tf,
            "lstm_bf16_check": lstm_bf16_check,
            "epoch_speedup_tf_vs_lstm": round(
                native_lstm["est_sec_per_epoch"] / max(native_tf["est_sec_per_epoch"], 1e-6),
                2,
            ),
            "token_throughput_speedup": round(
                native_tf["total_tokens_per_sec"] / max(native_lstm["total_tokens_per_sec"], 1e-6),
                2,
            ),
        },
        "matched_batch_32": {
            "lstm": matched_lstm,
            "transformer": matched_tf,
            "epoch_speedup_tf_vs_lstm": round(
                matched_lstm["est_sec_per_epoch"] / max(matched_tf["est_sec_per_epoch"], 1e-6),
                2,
            ),
            "token_throughput_speedup": round(
                matched_tf["total_tokens_per_sec"] / max(matched_lstm["total_tokens_per_sec"], 1e-6),
                2,
            ),
        },
    }


def _summarize_wandb_csv(csv_path: Path, logged_gpu: str, run_id: str) -> dict[str, Any] | None:
    """Summarize training/validation durations from an exported W&B run CSV."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    epochs = int(df["epoch"].max()) if "epoch" in df.columns else len(df)
    train_sec = float(df["train/time_sec"].sum()) if "train/time_sec" in df.columns else 0.0
    val_sec = float(df["val/time_sec"].sum()) if "val/time_sec" in df.columns else 0.0
    peak_mem = (
        round(float(df["system/gpu_mem_mb"].max()), 1)
        if "system/gpu_mem_mb" in df.columns and df["system/gpu_mem_mb"].notna().any()
        else None
    )
    return {
        "csv_path": str(csv_path),
        "wandb_run_id": run_id,
        "logged_gpu": logged_gpu,
        "epochs_logged": epochs,
        "total_train_sec": round(train_sec, 1),
        "avg_train_sec_per_epoch": round(train_sec / max(epochs, 1), 1),
        "total_val_sec": round(val_sec, 1),
        "total_wall_min": round((train_sec + val_sec) / 60.0, 2),
        "logged_peak_gpu_mem_mb": peak_mem,
    }


def load_wandb_logged_history(
    lstm_csv: Path,
    tf_csv: Path,
) -> dict[str, Any]:
    """Load historical W&B timings for reference (noting original training GPUs differed)."""
    return {
        "lstm": _summarize_wandb_csv(lstm_csv, "NVIDIA RTX A1000 Laptop GPU", "no2q2a5i"),
        "transformer": _summarize_wandb_csv(tf_csv, "NVIDIA GeForce RTX 4060 Laptop GPU", "875712um"),
    }


def _apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.linewidth": 0.7,
        }
    )


def plot_comparison_figures(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    """Generate two 2-panel ACL vector PDF charts and 300-DPI PNG previews."""
    _apply_publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    c_lstm, c_tf = "#0072B2", "#009E73"
    lbl_lstm = "Seq2Seq Bi-LSTM + Luong (26.31M)"
    lbl_tf = "Transformer-Small Pre-LN (11.48M)"

    # Figure 1: Test BLEU across source sentence length buckets (Greedy vs Beam)
    fig1, axes1 = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300, sharey=True)
    x = list(range(len(BUCKET_ORDER)))
    width = 0.36

    for ax, key, title in (
        (axes1[0], "test_greedy", "(a) Test Greedy Decoding (k = 1)"),
        (axes1[1], "test_beam", "(b) Test Beam Search (k = 4, α = 0.6)"),
    ):
        entry = report["quality"][key]
        lstm_vals = [entry["lstm"]["length_buckets"][b]["bleu"] for b in BUCKET_ORDER]
        tf_vals = [entry["transformer"]["length_buckets"][b]["bleu"] for b in BUCKET_ORDER]

        bars1 = ax.bar(
            [i - width / 2 for i in x],
            lstm_vals,
            width=width,
            color=c_lstm,
            alpha=0.92,
            label=lbl_lstm,
        )
        bars2 = ax.bar(
            [i + width / 2 for i in x],
            tf_vals,
            width=width,
            color=c_tf,
            alpha=0.92,
            label=lbl_tf,
        )
        for rect in bars1:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.35,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=c_lstm,
            )
        for rect in bars2:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.35,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=c_tf,
                fontweight="bold",
            )

        ax.set_title(title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\nwords" for b in BUCKET_ORDER])
        ax.set_ylim(0, 34.0)
        ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.45, color="#BDBDBD")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes1[0].set_ylabel("SacreBLEU")
    handles, labels = axes1[0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.01), ncol=2, frameon=False)
    fig1.subplots_adjust(top=0.80, bottom=0.19, left=0.08, right=0.985, wspace=0.10)

    fig1_pdf = output_dir / "bleu_by_length.pdf"
    fig1_png = output_dir / "bleu_by_length_preview.png"
    fig1.savefig(fig1_pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig1.savefig(fig1_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig1)

    # Figure 2: Cost & Speed comparison (Left: Normalized Training Cost on Same GPU, Right: Inference Speed vs BLEU)
    fig2, (ax_cost, ax_inf) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)
    bench = report.get("train_benchmark")
    if bench and "native_config" in bench:
        nat_lstm = bench["native_config"]["lstm"]
        nat_tf = bench["native_config"]["transformer"]
        lstm_raw = [
            nat_lstm["unique_params_millions"],
            nat_lstm["est_sec_per_epoch"] / 60.0,
            nat_lstm["peak_vram_allocated_mb"] / 1024.0,
        ]
        tf_raw = [
            nat_tf["unique_params_millions"],
            nat_tf["est_sec_per_epoch"] / 60.0,
            nat_tf["peak_vram_allocated_mb"] / 1024.0,
        ]
        lstm_pct = [100.0, 100.0, 100.0]
        tf_pct = [100.0 * t / max(l, 1e-9) for l, t in zip(lstm_raw, tf_raw)]
        raw_lstm_txt = [
            f"{lstm_raw[0]:.2f}M",
            f"{lstm_raw[1]:.1f}m",
            f"{lstm_raw[2]:.2f}GB",
        ]
        raw_tf_txt = [
            f"{tf_raw[0]:.2f}M\n({tf_pct[0]:.0f}%)",
            f"{tf_raw[1]:.2f}m\n({tf_pct[1]:.0f}%)",
            f"{tf_raw[2]:.2f}GB\n({tf_pct[2]:.0f}%)",
        ]
        cx = [0, 1, 2]
        b1 = ax_cost.bar([i - width / 2 for i in cx], lstm_pct, width=width, color=c_lstm, alpha=0.92, label=lbl_lstm)
        b2 = ax_cost.bar([i + width / 2 for i in cx], tf_pct, width=width, color=c_tf, alpha=0.92, label=lbl_tf)
        for rect, txt in zip(b1, raw_lstm_txt):
            ax_cost.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=6.7, color=c_lstm)
        for rect, txt in zip(b2, raw_tf_txt):
            ax_cost.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2.5, txt, ha="center", va="bottom", fontsize=6.5, color=c_tf, fontweight="bold")
        ax_cost.axhline(100.0, color="#9E9E9E", linestyle=":", linewidth=0.7)
        ax_cost.set_xticks(cx)
        ax_cost.set_xticklabels(["Unique\nParams", "Train Time /\nEpoch", "Peak Train\nVRAM"])
        ax_cost.set_ylim(0, 122.0)
        ax_cost.set_ylabel("Relative Cost (% of LSTM)")
        ax_cost.set_title("(a) Model & Training Cost (RTX 4060)", pad=6)
    else:
        fp_l = report["footprint"]["lstm"]
        fp_t = report["footprint"]["transformer"]
        ax_cost.bar([0, 1], [fp_l["unique_params_millions"], fp_t["unique_params_millions"]], color=[c_lstm, c_tf], width=0.45)
        ax_cost.set_xticks([0, 1])
        ax_cost.set_xticklabels(["Seq2Seq LSTM", "Transformer Pre-LN"])
        ax_cost.set_ylabel("Unique Params (M)")
        ax_cost.set_title("(a) Parameter Footprint", pad=6)

    ax_cost.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.45, color="#BDBDBD")
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)

    # Right subplot: Test Inference Speed (sent/s, log x-axis) vs Test BLEU
    tg = report["quality"]["test_greedy"]
    tb = report["quality"]["test_beam"]
    points = [
        ("LSTM Greedy", tg["lstm"]["sentences_per_sec"], tg["lstm"]["bleu"], c_lstm, "o", (-12, -12), "right", "top"),
        ("LSTM Beam k=4", tb["lstm"]["sentences_per_sec"], tb["lstm"]["bleu"], c_lstm, "s", (-4, -18), "center", "top"),
        ("TF Greedy", tg["transformer"]["sentences_per_sec"], tg["transformer"]["bleu"], c_tf, "o", (8, 12), "left", "bottom"),
        ("TF Beam k=4", tb["transformer"]["sentences_per_sec"], tb["transformer"]["bleu"], c_tf, "s", (8, 6), "left", "bottom"),
    ]
    for name, sps, bleu, col, mk, offset, ha, va in points:
        ax_inf.scatter([sps], [bleu], color=col, marker=mk, s=42, zorder=5)
        ax_inf.annotate(
            f"{name}\n({sps:.1f} s/s, {bleu:.2f})",
            xy=(sps, bleu),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=6.5,
            color=col,
            fontweight="bold" if "TF" in name else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0, shrinkB=3, alpha=0.8),
        )
    ax_inf.plot(
        [tg["lstm"]["sentences_per_sec"], tb["lstm"]["sentences_per_sec"]],
        [tg["lstm"]["bleu"], tb["lstm"]["bleu"]],
        color=c_lstm,
        linestyle="--",
        linewidth=1.1,
        alpha=0.75,
    )
    ax_inf.plot(
        [tg["transformer"]["sentences_per_sec"], tb["transformer"]["sentences_per_sec"]],
        [tg["transformer"]["bleu"], tb["transformer"]["bleu"]],
        color=c_tf,
        linestyle="-",
        linewidth=1.1,
        alpha=0.75,
    )
    ax_inf.set_xscale("log")
    ax_inf.set_xlim(1.5, 420)
    ax_inf.set_ylim(25.15, 28.65)
    ax_inf.set_xlabel("Test Decoding Speed (sentences/sec, log scale)")
    ax_inf.set_ylabel("Test SacreBLEU")
    ax_inf.set_title("(b) Inference Speed vs. Test BLEU", pad=6)
    ax_inf.grid(True, linestyle="--", linewidth=0.45, alpha=0.45, color="#BDBDBD")
    ax_inf.spines["top"].set_visible(False)
    ax_inf.spines["right"].set_visible(False)

    handles2, labels2 = ax_cost.get_legend_handles_labels()
    if handles2:
        fig2.legend(handles2, labels2, loc="upper center", bbox_to_anchor=(0.52, 1.01), ncol=2, frameon=False)
    fig2.subplots_adjust(top=0.80, bottom=0.19, left=0.08, right=0.985, wspace=0.28)

    fig2_pdf = output_dir / "efficiency_tradeoff.pdf"
    fig2_png = output_dir / "efficiency_tradeoff_preview.png"
    fig2.savefig(fig2_pdf, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig2.savefig(fig2_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig2)

    return {
        "bleu_by_length_pdf": str(fig1_pdf),
        "bleu_by_length_png": str(fig1_png),
        "efficiency_tradeoff_pdf": str(fig2_pdf),
        "efficiency_tradeoff_png": str(fig2_png),
    }


def export_markdown_and_latex(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Export ready-to-paste Markdown summary and ACL LaTeX tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fp_l = report["footprint"]["lstm"]
    fp_t = report["footprint"]["transformer"]
    q = report["quality"]

    md_lines = [
        "# Controlled Comparison: Seq2Seq Bi-LSTM (Luong) vs. Transformer-Small Pre-LN",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Unique Trainable Params: LSTM **`{fp_l['unique_trainable_params']:,}`** ({fp_l['unique_params_millions']:.2f}M, ckpt `{fp_l['checkpoint_size_mb']}` MB) vs. Transformer **`{fp_t['unique_trainable_params']:,}`** ({fp_t['unique_params_millions']:.2f}M, ckpt `{fp_t['checkpoint_size_mb']}` MB)",
        "",
        "## 1. Translation Quality & Statistical Significance (Paired Bootstrap, N=1000)",
        "",
        "| Setting | LSTM BLEU | Transformer BLEU | Δ BLEU | p-value (BLEU) | LSTM chrF2++ | TF chrF2++ | p-value (chrF2++) | LSTM PPL | TF PPL | LSTM Speed | TF Speed |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("val_greedy", "val_beam", "test_greedy", "test_beam"):
        row = q[key]
        sig_b = row["significance"]["bleu"]
        sig_c = row["significance"]["chrf2pp"]
        l, t = row["lstm"], row["transformer"]
        md_lines.append(
            f"| `{key}` | {l['bleu']:.2f}±{sig_b['lstm_ci95']:.2f} | **{t['bleu']:.2f}±{sig_b['transformer_ci95']:.2f}** "
            f"| **+{row['delta_bleu']:.2f}** | `{sig_b['p_value']:.4f}` | {l['chrf2pp']:.2f} | **{t['chrf2pp']:.2f}** "
            f"| `{sig_c['p_value']:.4f}` | {l['ppl']:.2f} | **{t['ppl']:.2f}** | {l['sentences_per_sec']:.2f}/s | {t['sentences_per_sec']:.2f}/s |"
        )

    bench = report.get("train_benchmark")
    if bench:
        md_lines.extend(
            [
                "",
                f"## 2. Controlled Training Cost Benchmark on `{bench['hardware']['gpu_name']}`",
                "",
                "| Setup | Model | AMP | Batch / Accum | Sample tgt_len | Est. Sec/Epoch | Est. Total Train | Throughput (tok/s) | Peak VRAM (MB) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for setup_name in ("native_config", "matched_batch_32"):
            sec = bench[setup_name]
            for tag, label in (("lstm", "Seq2Seq Bi-LSTM"), ("transformer", "Transformer Pre-LN")):
                b = sec[tag]
                md_lines.append(
                    f"| `{setup_name}` | {label} | `{b['amp_dtype']}` | `{b['batch_size']}x{b['grad_accum_steps']}` "
                    f"| `{b['sample_mean_tgt_len']:.1f}` (`{b['full_epoch_mean_tgt_len']:.1f}`) "
                    f"| {b['est_sec_per_epoch']:.1f}s | {b['est_total_train_min']:.1f}m ({b['planned_epochs']} ep) "
                    f"| {b['total_tokens_per_sec']:.0f} | {b['peak_vram_allocated_mb']:.1f} |"
                )
        bf16_chk = bench.get("native_config", {}).get("lstm_bf16_check")
        if bf16_chk:
            md_lines.append(
                f"| `native_bf16_check` | Seq2Seq Bi-LSTM | `{bf16_chk['amp_dtype']}` | `{bf16_chk['batch_size']}x{bf16_chk['grad_accum_steps']}` "
                f"| `{bf16_chk['sample_mean_tgt_len']:.1f}` (`{bf16_chk['full_epoch_mean_tgt_len']:.1f}`) "
                f"| {bf16_chk['est_sec_per_epoch']:.1f}s | {bf16_chk['est_total_train_min']:.1f}m ({bf16_chk['planned_epochs']} ep) "
                f"| {bf16_chk['total_tokens_per_sec']:.0f} | {bf16_chk['peak_vram_allocated_mb']:.1f} |"
            )

    md_path = output_dir / "comparison_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ACL-ready booktabs LaTeX table with statistical significance markers
    def _sig_mark(p_val: float) -> str:
        if p_val < 0.01:
            return "$^{\\dagger}$"
        if p_val < 0.05:
            return "$^{*}$"
        return ""

    vg, vb = q["val_greedy"], q["val_beam"]
    tg, tb = q["test_greedy"], q["test_beam"]
    tex_lines = [
        "% Auto-generated by scripts/compare_models.py (requires \\usepackage{booktabs})",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Params} & \\textbf{Val Greedy} & \\textbf{Val Beam} & \\textbf{Test Greedy} & \\textbf{Test Beam} & \\textbf{Test chrF2++} & \\textbf{Test PPL} \\\\",
        "\\midrule",
        f"Seq2Seq Bi-LSTM + Luong & {fp_l['unique_params_millions']:.2f}M & {vg['lstm']['bleu']:.2f} & {vb['lstm']['bleu']:.2f} & {tg['lstm']['bleu']:.2f} & {tb['lstm']['bleu']:.2f} & {tb['lstm']['chrf2pp']:.2f} & {tb['lstm']['ppl']:.2f} \\\\",
        (
            f"Transformer-Small (Pre-LN) & \\textbf{{{fp_t['unique_params_millions']:.2f}M}} "
            f"& \\textbf{{{vg['transformer']['bleu']:.2f}}}{_sig_mark(vg['significance']['bleu']['p_value'])} "
            f"& \\textbf{{{vb['transformer']['bleu']:.2f}}}{_sig_mark(vb['significance']['bleu']['p_value'])} "
            f"& \\textbf{{{tg['transformer']['bleu']:.2f}}}{_sig_mark(tg['significance']['bleu']['p_value'])} "
            f"& \\textbf{{{tb['transformer']['bleu']:.2f}}}{_sig_mark(tb['significance']['bleu']['p_value'])} "
            f"& \\textbf{{{tb['transformer']['chrf2pp']:.2f}}}{_sig_mark(tb['significance']['chrf2pp']['p_value'])} "
            f"& \\textbf{{{tb['transformer']['ppl']:.2f}}} \\\\"
        ),
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Controlled comparison on IWSLT'15 En--Vi (\\texttt{tst2012} val, \\texttt{tst2013} test). Beam search uses $k=4, \\alpha=0.6$. $^{\\dagger}$ denotes statistically significant improvement over Seq2Seq Bi-LSTM at $p < 0.01$ (paired bootstrap resampling, $N = 1000$).}",
        "\\label{tab:lstm-vs-transformer}",
        "\\end{table*}",
    ]
    tex_path = output_dir / "comparison_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    stale_tex = output_dir / "comparison_tables.tex"
    if stale_tex.exists():
        stale_tex.unlink()
    return md_path, tex_path


def run_comparison(
    lstm_cfg: Path = DEFAULT_LSTM_CONFIG,
    lstm_ckpt: Path | None = None,
    lstm_eval_dir: Path = DEFAULT_LSTM_EVAL_DIR,
    lstm_wandb_csv: Path = DEFAULT_LSTM_WANDB_CSV,
    tf_cfg: Path = DEFAULT_TF_CONFIG,
    tf_ckpt: Path = DEFAULT_TF_CKPT,
    tf_eval_dir: Path = DEFAULT_TF_EVAL_DIR,
    tf_wandb_csv: Path = DEFAULT_TF_WANDB_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    device_arg: str = "auto",
    run_eval: bool = False,
    benchmark_train: bool = False,
    warmup_batches: int = 10,
    bench_batches: int = 120,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full comparison pipeline, export JSON/Markdown/LaTeX/figures, and return report."""
    resolved_lstm_ckpt = lstm_ckpt or resolve_default_lstm_checkpoint()
    torch_device = resolve_device(device_arg)

    footprint = {
        "lstm": inspect_model_footprint(lstm_cfg, resolved_lstm_ckpt),
        "transformer": inspect_model_footprint(tf_cfg, tf_ckpt),
    }
    eval_suite = load_or_run_eval_suite(
        lstm_cfg=lstm_cfg,
        lstm_ckpt=resolved_lstm_ckpt,
        lstm_eval_dir=lstm_eval_dir,
        tf_cfg=tf_cfg,
        tf_ckpt=tf_ckpt,
        tf_eval_dir=tf_eval_dir,
        device=device_arg,
        run_eval=run_eval,
    )
    quality = compute_quality_and_significance(eval_suite, n_bootstrap=n_bootstrap)
    wandb_history = load_wandb_logged_history(lstm_wandb_csv, tf_wandb_csv)

    train_benchmark = None
    if benchmark_train:
        train_benchmark = run_controlled_train_benchmarks(
            lstm_cfg=lstm_cfg,
            lstm_ckpt=resolved_lstm_ckpt,
            tf_cfg=tf_cfg,
            tf_ckpt=tf_ckpt,
            device=torch_device,
            warmup_batches=warmup_batches,
            bench_batches=bench_batches,
            seed=seed,
        )

    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "footprint": footprint,
        "quality": quality,
        "wandb_logged_history": wandb_history,
        "train_benchmark": train_benchmark,
    }
    figures = plot_comparison_figures(report, output_dir)
    report["figures"] = figures

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path, tex_path = export_markdown_and_latex(report, output_dir)
    report["artifacts"] = {
        "json": str(report_path),
        "markdown": str(md_path),
        "latex": str(tex_path),
        **figures,
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="So sanh co kiem soat Seq2Seq Bi-LSTM vs Transformer Pre-LN (BLEU, chi phi, thoi gian)."
    )
    parser.add_argument("--lstm-config", type=Path, default=DEFAULT_LSTM_CONFIG)
    parser.add_argument("--lstm-checkpoint", type=Path, default=None)
    parser.add_argument("--lstm-eval-dir", type=Path, default=DEFAULT_LSTM_EVAL_DIR)
    parser.add_argument("--lstm-wandb-csv", type=Path, default=DEFAULT_LSTM_WANDB_CSV)
    parser.add_argument("--transformer-config", type=Path, default=DEFAULT_TF_CONFIG)
    parser.add_argument("--transformer-checkpoint", type=Path, default=DEFAULT_TF_CKPT)
    parser.add_argument("--transformer-eval-dir", type=Path, default=DEFAULT_TF_EVAL_DIR)
    parser.add_argument("--transformer-wandb-csv", type=Path, default=DEFAULT_TF_WANDB_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Cham lai val/test (Greedy & Beam) truc tiep tu checkpoint .pt.",
    )
    parser.add_argument(
        "--benchmark-train",
        action="store_true",
        help="Chay benchmark toc do huan luyen va Peak VRAM tren cung 1 GPU.",
    )
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--bench-batches", type=int, default=120)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    report = run_comparison(
        lstm_cfg=args.lstm_config,
        lstm_ckpt=args.lstm_checkpoint,
        lstm_eval_dir=args.lstm_eval_dir,
        lstm_wandb_csv=args.lstm_wandb_csv,
        tf_cfg=args.transformer_config,
        tf_ckpt=args.transformer_checkpoint,
        tf_eval_dir=args.transformer_eval_dir,
        tf_wandb_csv=args.transformer_wandb_csv,
        output_dir=args.output_dir,
        device_arg=args.device,
        run_eval=args.run_eval,
        benchmark_train=args.benchmark_train,
        warmup_batches=args.warmup_batches,
        bench_batches=args.bench_batches,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    print("=== SUMMARY ===")
    print(Path(report["artifacts"]["markdown"]).read_text(encoding="utf-8"))
    print(f"Saved JSON report : {report['artifacts']['json']}")
    print(f"Saved LaTeX table : {report['artifacts']['latex']}")
    print(f"Saved Figures     : {report['artifacts']['bleu_by_length_pdf']}, {report['artifacts']['efficiency_tradeoff_pdf']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
