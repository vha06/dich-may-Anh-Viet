"""Stage `benchmark`: hardware-dependent training & inference benchmarks (Tables 5 & 6)."""

from __future__ import annotations

import gc
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.reproduce.common import (
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    _write_json,
    count_model_parameters,
    ensure_prerequisites,
    get_or_run_prediction,
    load_tokenizers_from_dir,
    resolve_model_paths,
)
from scripts.train import build_model_from_config, build_optimizer_from_config, load_config, resolve_device, set_seed
from src.data.dataset import build_dataloaders
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, PAD_ID
from src.training import TranslationLoss, build_forward_adapter
from src.training.trainer import _resolve_amp_setup


def benchmark_training_throughput(
    *,
    model_key: str,
    data_dir: Path,
    checkpoints_dir: Path,
    device: torch.device,
    warmup_batches: int = 10,
    bench_batches: int = 120,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    amp_dtype_override: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark sync-free stratified training throughput and Peak VRAM on GPU."""
    set_seed(seed)
    spec, cfg_path, ckpt_path = resolve_model_paths(model_key, checkpoints_dir=checkpoints_dir)
    cfg = load_config(cfg_path)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    batch_size = int(batch_size_override or data_cfg.get("batch_size", 64))
    grad_accum = int(grad_accum_override or train_cfg.get("grad_accum_steps", 1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    max_len = int(data_cfg.get("max_len", DEFAULT_MAX_SEQ_LEN))

    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    loaders = build_dataloaders(
        processed_dir=data_dir / "processed",
        src_tokenizer=src_tok,
        tgt_tokenizer=tgt_tok,
        batch_size=batch_size,
        max_len=max_len,
        pre_tokenize=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        use_bucketing=bool(data_cfg.get("use_bucketing", True)),
    )
    all_batches = list(loaders["train"])
    batches_per_epoch = len(all_batches)
    n_warmup = min(warmup_batches, batches_per_epoch)
    n_bench = min(bench_batches, batches_per_epoch)

    tgt_lens = np.array([int(b["tgt_input_ids"].shape[1]) for b in all_batches], dtype=np.int64)
    order = np.argsort(tgt_lens, kind="stable")
    warm_idx = order[np.linspace(0, batches_per_epoch - 1, n_warmup, dtype=int)].tolist()
    sample_idx = order[np.linspace(0, batches_per_epoch - 1, n_bench, dtype=int)].tolist()
    random.Random(seed).shuffle(sample_idx)

    warmup_list = [all_batches[i] for i in warm_idx]
    sample_list = [all_batches[i] for i in sample_idx]

    total_sentences = sum(int(b["src_ids"].size(0)) for b in sample_list)
    total_src_tokens = sum(int((b["src_ids"] != PAD_ID).sum().item()) for b in sample_list)
    total_tgt_tokens = sum(int((b["tgt_output_ids"] != PAD_ID).sum().item()) for b in sample_list)

    model = build_model_from_config(cfg).to(device)
    param_stats = count_model_parameters(model, checkpoint_path=ckpt_path)
    optimizer = build_optimizer_from_config(model, train_cfg)
    loss_fn = TranslationLoss(pad_id=PAD_ID, label_smoothing=float(train_cfg.get("label_smoothing", 0.1)))
    forward_fn = build_forward_adapter(model, pad_id=PAD_ID)

    resolved_amp = str(amp_dtype_override or train_cfg.get("amp_dtype", "auto"))
    amp_enabled, amp_dtype, use_scaler = _resolve_amp_setup(
        use_amp=bool(train_cfg.get("use_amp", True)),
        amp_dtype=resolved_amp,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    def _step(step_idx: int, total_steps: int, raw_b: dict[str, torch.Tensor]) -> None:
        batch = {k: v.to(device, non_blocking=True) for k, v in raw_b.items()}
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = forward_fn(model, batch, 1.0)
            loss, _ = loss_fn(logits, batch["tgt_output_ids"])
            scaled_loss = loss / grad_accum
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == total_steps):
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

    for w_i, rb in enumerate(warmup_list):
        _step(w_i, n_warmup, rb)

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for b_i, rb in enumerate(sample_list):
        _step(b_i, n_bench, rb)

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
    else:
        peak_alloc_mb = 0.0
        peak_reserved_mb = 0.0

    elapsed = max(time.perf_counter() - t0, 1e-6)
    sec_per_batch = elapsed / max(n_bench, 1)
    est_sec_per_epoch = sec_per_batch * batches_per_epoch
    result = {
        "model_key": model_key,
        "label": spec.label,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_enabled else "fp32",
        "warmup_batches": n_warmup,
        "bench_batches": n_bench,
        "batches_per_epoch": batches_per_epoch,
        "est_sec_per_epoch": round(est_sec_per_epoch, 2),
        "tgt_tokens_per_sec": round(total_tgt_tokens / elapsed, 1),
        "total_tokens_per_sec": round((total_src_tokens + total_tgt_tokens) / elapsed, 1),
        "sentences_per_sec": round(total_sentences / elapsed, 2),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        **param_stats,
    }

    del model, optimizer, scaler, all_batches, sample_list, warmup_list, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_stage_benchmark(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str = "auto",
    warmup_batches: int = 10,
    bench_batches: int = 120,
    include_layers2: bool = True,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stage `benchmark`: Tables 5 & 6 hardware training + inference timing."""
    required = ["baseline_lstm", "transformer_preln"]
    if include_layers2:
        required.append("transformer_ablation_layers2")
    ensure_prerequisites(data_dir, checkpoints_dir, required)
    print("\n==================== STAGE: BENCHMARK (Bang 5 & 6) ====================", flush=True)

    torch_device = resolve_device(device)
    gpu_name = torch.cuda.get_device_name(torch_device) if torch_device.type == "cuda" else "CPU"
    matched_batches = min(bench_batches, 80)

    print(f"[Bang 5] Do huan luyen phan tang tren {gpu_name} ({torch_device})...", flush=True)
    native_lstm = benchmark_training_throughput(
        model_key="baseline_lstm",
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="float16",
    )
    lstm_bf16_check = benchmark_training_throughput(
        model_key="baseline_lstm",
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="bfloat16",
    )
    native_tf = benchmark_training_throughput(
        model_key="transformer_preln",
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        warmup_batches=warmup_batches,
        bench_batches=bench_batches,
        amp_dtype_override="bfloat16",
    )
    matched_lstm = benchmark_training_throughput(
        model_key="baseline_lstm",
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        warmup_batches=warmup_batches,
        bench_batches=matched_batches,
        batch_size_override=32,
        grad_accum_override=1,
        amp_dtype_override="float16",
    )
    matched_tf = benchmark_training_throughput(
        model_key="transformer_preln",
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        warmup_batches=warmup_batches,
        bench_batches=matched_batches,
        batch_size_override=32,
        grad_accum_override=1,
        amp_dtype_override="bfloat16",
    )

    layers2_bench = (
        benchmark_training_throughput(
            model_key="transformer_ablation_layers2",
            data_dir=data_dir,
            checkpoints_dir=checkpoints_dir,
            device=torch_device,
            warmup_batches=warmup_batches,
            bench_batches=matched_batches,
            amp_dtype_override="bfloat16",
        )
        if include_layers2
        else None
    )

    print("[Bang 6] Do suy luan thuc te (force=True de do toc do truc tiep)...", flush=True)
    active_cache = model_cache if model_cache is not None else {}
    inference_timings: dict[str, dict[str, Any]] = {}
    for model_key in ("baseline_lstm", "transformer_preln"):
        inference_timings[model_key] = {}
        for split, strategy, k_val, lp_val in (
            ("val", "greedy", 1, 0.0),
            ("val", "beam", 4, 0.6),
            ("test", "greedy", 1, 0.0),
            ("test", "beam", 4, 0.6),
        ):
            r = get_or_run_prediction(
                model_key=model_key,
                split=split,
                strategy=strategy,
                beam_size=k_val,
                length_penalty=lp_val,
                output_dir=output_dir,
                data_dir=data_dir,
                checkpoints_dir=checkpoints_dir,
                device=torch_device,
                force=True,
                compute_ppl=False,
                model_cache=active_cache,
            )
            ms_per_sentence = round(1000.0 * r["elapsed_sec"] / max(r["num_sentences"], 1), 2)
            inference_timings[model_key][f"{split}_{strategy}"] = {
                "elapsed_sec": r["elapsed_sec"],
                "sentences_per_sec": r["sentences_per_sec"],
                "ms_per_sentence": ms_per_sentence,
                "num_sentences": r["num_sentences"],
                "bleu": r["bleu"],
            }

    inference_timings["speedup_lstm_over_tf"] = {
        cfg_key: round(
            inference_timings["baseline_lstm"][cfg_key]["sentences_per_sec"]
            / max(inference_timings["transformer_preln"][cfg_key]["sentences_per_sec"], 1e-6),
            2,
        )
        for cfg_key in ("val_greedy", "val_beam", "test_greedy", "test_beam")
    }

    payload = {
        "stage": "benchmark",
        "hardware": {
            "device": str(torch_device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "table5_training_benchmark": {
            "native_config": {
                "lstm": native_lstm,
                "lstm_bf16_check": lstm_bf16_check,
                "transformer": native_tf,
                "layers2": layers2_bench,
            },
            "matched_batch_32": {
                "lstm": matched_lstm,
                "transformer": matched_tf,
            },
        },
        "table6_inference_benchmark": inference_timings,
    }
    _write_json(output_dir / "stage_benchmark.json", payload)
    return payload
