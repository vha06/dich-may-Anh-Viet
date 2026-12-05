"""Stage `ablations`: reproduce Table 7 (Ablations #1-#3), Table 8 + Head Specialization, Table 9 (Beam Sweep), and Table 10 (Length Buckets)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from scripts.reproduce.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    REPO_ROOT,
    _write_json,
    build_split_dataloader,
    compute_length_buckets,
    count_model_parameters,
    ensure_prerequisites,
    get_or_run_prediction,
    load_model_for_eval,
    load_split_texts,
    load_tokenizers_from_dir,
    resolve_model_paths,
    run_paired_bootstrap,
)
from scripts.train import build_model_from_config, build_optimizer_from_config, load_config, resolve_device
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, PAD_ID
from src.training import TranslationLoss, build_forward_adapter
from src.training.trainer import _resolve_amp_setup

ABLATION_MODELS: tuple[str, ...] = (
    "transformer_postln_collapse",
    "transformer_ablation_postln",
    "transformer_ablation_heads1",
    "transformer_ablation_layers2",
)

TABLE7_VARIANTS: tuple[str, ...] = (
    "transformer_preln",
    "transformer_ablation_postln",
    "transformer_ablation_heads1",
    "transformer_ablation_layers2",
)

HISTORY_RELPATHS: dict[str, str] = {
    "transformer_postln_collapse": "outputs/transformer_small_postln_collapse/history.json",
    "transformer_ablation_postln": "outputs/ablation/postln/history.json",
    "transformer_preln": "outputs/transformer_small_preln/history.json",
    "transformer_ablation_heads1": "outputs/ablation/heads1/history.json",
    "transformer_ablation_layers2": "outputs/ablation/layers2/history.json",
}

SPLIT_STRATEGIES: tuple[tuple[str, str, int, float], ...] = (
    ("val", "greedy", 1, 0.0),
    ("val", "beam", 4, 0.6),
    ("test", "greedy", 1, 0.0),
    ("test", "beam", 4, 0.6),
)


def _probe_training_peak_vram(
    model_key: str,
    data_dir: Path,
    checkpoints_dir: Path,
    device: torch.device,
) -> float | None:
    """Measure quick Peak Allocated VRAM (MB) over 5 training micro-batches on CUDA."""
    if device.type != "cuda":
        return None
    _, cfg_path, _ = resolve_model_paths(model_key, checkpoints_dir=checkpoints_dir)
    cfg = load_config(cfg_path)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    batch_size = int(data_cfg.get("batch_size", 64))
    max_len = int(data_cfg.get("max_len", DEFAULT_MAX_SEQ_LEN))
    _, loader = build_split_dataloader(
        data_dir, "val", src_tok, tgt_tok, batch_size=batch_size, max_len=max_len, pin_memory=True
    )
    sample_batches = []
    for i, b in enumerate(loader):
        sample_batches.append(b)
        if i >= 6:
            break

    model = build_model_from_config(cfg).to(device)
    optimizer = build_optimizer_from_config(model, train_cfg)
    loss_fn = TranslationLoss(pad_id=PAD_ID, label_smoothing=float(train_cfg.get("label_smoothing", 0.1)))
    forward_fn = build_forward_adapter(model, pad_id=PAD_ID)
    amp_enabled, amp_dtype, _ = _resolve_amp_setup(
        use_amp=bool(train_cfg.get("use_amp", True)),
        amp_dtype=str(train_cfg.get("amp_dtype", "auto")),
        device=device,
    )

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for raw_b in sample_batches:
        batch = {k: v.to(device, non_blocking=True) for k, v in raw_b.items()}
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = forward_fn(model, batch, 1.0)
            loss, _ = loss_fn(logits, batch["tgt_output_ids"])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)

    del model, optimizer, sample_batches, loader
    gc.collect()
    torch.cuda.empty_cache()
    return peak_mb


def _read_grad_norm_from_history(model_key: str) -> dict[str, Any]:
    """Read E1/final grad_norm from local training history.json if present."""
    rel = HISTORY_RELPATHS.get(model_key)
    if rel:
        hist_path = REPO_ROOT / rel
        if hist_path.exists():
            data = json.loads(hist_path.read_text(encoding="utf-8"))
            epochs = data if isinstance(data, list) else data.get("history", [])
            if epochs:
                e1 = epochs[0].get("grad_norm")
                last = epochs[-1].get("grad_norm")
                return {
                    "source": str(hist_path),
                    "epoch1_grad_norm": round(float(e1), 4) if e1 is not None else None,
                    "final_grad_norm": round(float(last), 4) if last is not None else None,
                    "num_epochs": len(epochs),
                }
    return {
        "source": "training_log_only",
        "epoch1_grad_norm": None,
        "final_grad_norm": None,
        "note": "grad_norm duoc ghi trong nhat ky huan luyen/W&B khi train, khong luu trong file .pt.",
    }


def compute_table8_and_head_specialization(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str | torch.device = "auto",
    num_head_sentences: int = 64,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Table 8 (val[0] representation health) & 64-sentence Head Specialization."""
    torch_device = resolve_device(device) if isinstance(device, str) else device
    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    val_en, val_vi = load_split_texts(data_dir, "val")

    s0 = torch.tensor(
        [src_tok.encode(val_en[0], add_special_tokens=True, max_len=DEFAULT_MAX_SEQ_LEN)],
        device=torch_device,
    )
    t0 = torch.tensor(
        [tgt_tok.encode(val_vi[0], add_special_tokens=True, max_len=DEFAULT_MAX_SEQ_LEN)],
        device=torch_device,
    )
    seq_len_s = int(s0.shape[1])
    seq_len_t_in = int(t0[:, :-1].shape[1])

    diag_models = (
        "transformer_postln_collapse",
        "transformer_ablation_postln",
        "transformer_preln",
        "transformer_ablation_heads1",
    )
    rep_health: dict[str, Any] = {}

    for key in diag_models:
        model, _, _ = load_model_for_eval(
            key, torch_device, checkpoints_dir=checkpoints_dir, model_cache=model_cache
        )
        with torch.no_grad():
            src_mask = (s0 != PAD_ID).unsqueeze(1).unsqueeze(2)
            h = model.pos_encoding(model.src_embedding(s0))
            layer_stats = []
            for l_idx, layer in enumerate(model.encoder.layers):
                h, _ = layer(h, src_mask=src_mask, store_attn=True)
                layer_stats.append(
                    {
                        "layer": l_idx,
                        "std_pos": round(float(h[0].std(dim=0).mean().item()), 4),
                        "std_dim": round(float(h[0].std(dim=-1).mean().item()), 4),
                    }
                )
            enc_out = (
                model.encoder.final_norm(h)
                if getattr(model.encoder, "final_norm", None) is not None
                else h
            )
            e = enc_out[0]
            e_norm = F.normalize(e, dim=-1)
            sim = e_norm @ e_norm.T
            off_diag = ~torch.eye(seq_len_s, dtype=torch.bool, device=torch_device)
            enc_out_std_pos = round(float(e.std(dim=0).mean().item()), 4)
            enc_out_cos_sim = round(float(sim[off_diag].mean().item()), 4)

            model(s0, t0[:, :-1], store_attn=True)
            maps = model.get_attention_maps()
            dec_cross_entropy = []
            for w in maps["decoder_cross"]:
                p = w[0].float().clamp_min(1e-12)
                dec_cross_entropy.append(round(float((-(p * p.log()).sum(dim=-1)).mean().item()), 3))

        rep_health[key] = {
            "encoder_layers": layer_stats,
            "enc_out_std_pos": enc_out_std_pos,
            "enc_out_cos_sim": enc_out_cos_sim,
            "dec_cross_entropy": dec_cross_entropy,
            "grad_norm": _read_grad_norm_from_history(key),
        }

    # 64-sentence Head Specialization (4-head Pre-LN vs 1-head Pre-LN)
    n_sent = min(num_head_sentences, len(val_en))
    head_spec: dict[str, Any] = {"num_sentences": n_sent}

    for tag, key in (("4h", "transformer_preln"), ("1h", "transformer_ablation_heads1")):
        model, _, _ = load_model_for_eval(
            key, torch_device, checkpoints_dir=checkpoints_dir, model_cache=model_cache
        )
        n_layers = len(model.encoder.layers)
        n_heads = int(model.encoder.layers[0].num_heads)
        jsd_sums = {k: [0.0] * n_layers for k in ("encoder_self", "decoder_self", "decoder_cross")}
        enc_dist_sums = [torch.zeros(n_heads, dtype=torch.float64) for _ in range(n_layers)]
        dec_self_dist_sums = [torch.zeros(n_heads, dtype=torch.float64) for _ in range(n_layers)]
        dec_cross_l0_head_ent = torch.zeros(n_heads, dtype=torch.float64)

        with torch.no_grad():
            for i in range(n_sent):
                si = torch.tensor(
                    [src_tok.encode(val_en[i], add_special_tokens=True, max_len=DEFAULT_MAX_SEQ_LEN)],
                    device=torch_device,
                )
                ti = torch.tensor(
                    [tgt_tok.encode(val_vi[i], add_special_tokens=True, max_len=DEFAULT_MAX_SEQ_LEN)],
                    device=torch_device,
                )
                model(si, ti[:, :-1], store_attn=True)
                maps = model.get_attention_maps()

                if n_heads > 1:
                    for kind in ("encoder_self", "decoder_self", "decoder_cross"):
                        for l_idx, w in enumerate(maps[kind]):
                            p = w[0].float().clamp_min(1e-12)
                            pair_vals = []
                            for h1 in range(n_heads):
                                for h2 in range(h1 + 1, n_heads):
                                    mid = 0.5 * (p[h1] + p[h2])
                                    kl1 = (p[h1] * (p[h1].log2() - mid.log2())).sum(dim=-1)
                                    kl2 = (p[h2] * (p[h2].log2() - mid.log2())).sum(dim=-1)
                                    pair_vals.append(float((0.5 * (kl1 + kl2)).mean().item()))
                            jsd_sums[kind][l_idx] += sum(pair_vals) / len(pair_vals)

                for l_idx, w in enumerate(maps["encoder_self"]):
                    p = w[0].float()
                    s_len = p.shape[1]
                    pos_idx = torch.arange(s_len, device=torch_device, dtype=torch.float32)
                    dmat = (pos_idx[:, None] - pos_idx[None, :]).abs()
                    enc_dist_sums[l_idx] += (p * dmat).sum(dim=-1).mean(dim=-1).cpu().double()

                for l_idx, w in enumerate(maps["decoder_self"]):
                    p = w[0].float()
                    t_len = p.shape[1]
                    pos_idx = torch.arange(t_len, device=torch_device, dtype=torch.float32)
                    dmat = (pos_idx[:, None] - pos_idx[None, :]).abs()
                    dec_self_dist_sums[l_idx] += (p * dmat).sum(dim=-1).mean(dim=-1).cpu().double()

                p_l0 = maps["decoder_cross"][0][0].float().clamp_min(1e-12)
                dec_cross_l0_head_ent += (-(p_l0 * p_l0.log()).sum(dim=-1).mean(dim=-1)).cpu().double()

        head_spec[tag] = {
            "num_heads": n_heads,
            "jsd_bits": (
                {kind: [round(x / n_sent, 4) for x in vals] for kind, vals in jsd_sums.items()}
                if n_heads > 1
                else None
            ),
            "dec_cross_l0_head_entropy_nats": [
                round(x / n_sent, 3) for x in dec_cross_l0_head_ent.tolist()
            ],
            "encoder_self_mean_distance": [
                [round(v / n_sent, 2) for v in row.tolist()] for row in enc_dist_sums
            ],
            "decoder_self_mean_distance": [
                [round(v / n_sent, 2) for v in row.tolist()] for row in dec_self_dist_sums
            ],
        }

    return {
        "val0_source_len": seq_len_s,
        "val0_target_input_len": seq_len_t_in,
        "uniform_entropy_ceiling": round(math.log(seq_len_s), 3),
        "representation_health": rep_health,
        "head_specialization": head_spec,
    }


def run_stage_ablations(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str = "auto",
    force: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    skip_vram_probe: bool = False,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stage `ablations`: Tables 7, 8 + Head Specialization, 9, and 10."""
    required = ("baseline_lstm", "transformer_preln", *ABLATION_MODELS)
    ensure_prerequisites(data_dir, checkpoints_dir, required)
    print("\n==================== STAGE: ABLATIONS (Bang 7, 8, 9, 10) ====================", flush=True)

    torch_device = resolve_device(device)
    active_cache = model_cache if model_cache is not None else {}

    # 1. Table 7: Architecture ablations (#1-#3)
    print("[Bang 7] Dang chay Ablation #1-#3 va Paired Bootstrap so voi Pre-LN...", flush=True)
    eval_records: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in TABLE7_VARIANTS}
    for key in TABLE7_VARIANTS:
        for split, strategy, beam_size, lp in SPLIT_STRATEGIES:
            cfg_key = f"{split}_{strategy}"
            eval_records[key][cfg_key] = get_or_run_prediction(
                model_key=key,
                split=split,
                strategy=strategy,
                beam_size=beam_size,
                length_penalty=lp,
                output_dir=output_dir,
                data_dir=data_dir,
                checkpoints_dir=checkpoints_dir,
                device=torch_device,
                force=force,
                compute_ppl=True,
                model_cache=active_cache,
            )

    collapse_val_greedy = get_or_run_prediction(
        model_key="transformer_postln_collapse",
        split="val",
        strategy="greedy",
        beam_size=1,
        length_penalty=0.0,
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        force=force,
        compute_ppl=True,
        model_cache=active_cache,
    )

    footprints_t7: dict[str, Any] = {}
    for key in ("transformer_postln_collapse", *TABLE7_VARIANTS):
        _, cfg_path, ckpt_path = resolve_model_paths(key, checkpoints_dir=checkpoints_dir)
        cfg = load_config(cfg_path)
        m_cpu = build_model_from_config(cfg)
        p_stats = count_model_parameters(m_cpu, checkpoint_path=ckpt_path)
        del m_cpu
        peak_vram = None if skip_vram_probe else _probe_training_peak_vram(key, data_dir, checkpoints_dir, torch_device)
        footprints_t7[key] = {**p_stats, "peak_vram_probe_mb": peak_vram}

    sig_vs_preln: dict[str, dict[str, Any]] = {}
    for cand_key in ("transformer_ablation_postln", "transformer_ablation_heads1", "transformer_ablation_layers2"):
        sig_vs_preln[cand_key] = {}
        for split, strategy, _, _ in SPLIT_STRATEGIES:
            cfg_key = f"{split}_{strategy}"
            base_r = eval_records["transformer_preln"][cfg_key]
            cand_r = eval_records[cand_key][cfg_key]
            # Base = ablation variant, Cand = transformer_preln so delta = Pre-LN - variant (or check direction)
            sig = run_paired_bootstrap(
                base_name=cand_key,
                base_preds=cand_r["predictions"],
                cand_name="transformer_preln",
                cand_preds=base_r["predictions"],
                refs=base_r["references"],
                n_samples=n_bootstrap,
                seed=bootstrap_seed,
            )
            sig_vs_preln[cand_key][cfg_key] = sig

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k not in ("predictions", "references", "src_lines")}

    table7 = {
        "footprints": footprints_t7,
        "postln_collapse_val_greedy": _strip(collapse_val_greedy),
        "variants": {
            k: {cfg_key: _strip(r) for cfg_key, r in cfgs.items()}
            for k, cfgs in eval_records.items()
        },
        "significance_preln_minus_variant": sig_vs_preln,
    }

    # 2. Table 8 & Head Specialization
    print("[Bang 8] Dang do chi so sụp do Post-LN (val[0]) va Head Specialization (64 cau val)...", flush=True)
    table8 = compute_table8_and_head_specialization(
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        model_cache=active_cache,
    )

    # 3. Table 9: Ablation #4 Beam Search Sweep (k, alpha)
    print("[Bang 9] Dang quet luoi Beam Search (k, alpha) tren val va xac nhan tren test...", flush=True)
    val_grid_specs: list[tuple[str, int, float]] = [
        ("greedy", 1, 0.0),
        ("beam", 2, 0.6),
        ("beam", 4, 0.6),
        ("beam", 6, 0.6),
        ("beam", 4, 0.0),
        ("beam", 4, 0.8),
        ("beam", 4, 1.0),
        ("beam", 4, 1.2),
        ("beam", 6, 1.2),
    ]
    val_sweep_results: dict[str, dict[str, Any]] = {}
    for strategy, k_val, a_val in val_grid_specs:
        tag = f"k{k_val}_a{a_val:.1f}" if strategy == "beam" else "k1_greedy"
        val_sweep_results[tag] = get_or_run_prediction(
            model_key="transformer_preln",
            split="val",
            strategy=strategy,
            beam_size=k_val,
            length_penalty=a_val,
            output_dir=output_dir,
            data_dir=data_dir,
            checkpoints_dir=checkpoints_dir,
            device=torch_device,
            force=force,
            compute_ppl=False,
            model_cache=active_cache,
        )

    test_confirm_specs: list[tuple[str, str, int, float]] = [
        ("k1_greedy", "greedy", 1, 0.0),
        ("k4_a0.6", "beam", 4, 0.6),
        ("k6_a1.2", "beam", 6, 1.2),
    ]
    test_confirm_results: dict[str, dict[str, Any]] = {}
    for tag, strategy, k_val, a_val in test_confirm_specs:
        test_confirm_results[tag] = get_or_run_prediction(
            model_key="transformer_preln",
            split="test",
            strategy=strategy,
            beam_size=k_val,
            length_penalty=a_val,
            output_dir=output_dir,
            data_dir=data_dir,
            checkpoints_dir=checkpoints_dir,
            device=torch_device,
            force=force,
            compute_ppl=False,
            model_cache=active_cache,
        )

    table9_sig = {
        "val_beam4_vs_greedy": run_paired_bootstrap(
            base_name="val_k1_greedy",
            base_preds=val_sweep_results["k1_greedy"]["predictions"],
            cand_name="val_k4_a0.6",
            cand_preds=val_sweep_results["k4_a0.6"]["predictions"],
            refs=val_sweep_results["k1_greedy"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "val_k6a06_vs_k4a06": run_paired_bootstrap(
            base_name="val_k4_a0.6",
            base_preds=val_sweep_results["k4_a0.6"]["predictions"],
            cand_name="val_k6_a0.6",
            cand_preds=val_sweep_results["k6_a0.6"]["predictions"],
            refs=val_sweep_results["k4_a0.6"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "val_k4a00_vs_k4a06": run_paired_bootstrap(
            base_name="val_k4_a0.6",
            base_preds=val_sweep_results["k4_a0.6"]["predictions"],
            cand_name="val_k4_a0.0",
            cand_preds=val_sweep_results["k4_a0.0"]["predictions"],
            refs=val_sweep_results["k4_a0.6"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "val_k4a12_vs_k4a06": run_paired_bootstrap(
            base_name="val_k4_a0.6",
            base_preds=val_sweep_results["k4_a0.6"]["predictions"],
            cand_name="val_k4_a1.2",
            cand_preds=val_sweep_results["k4_a1.2"]["predictions"],
            refs=val_sweep_results["k4_a0.6"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "val_k6a12_vs_k4a06": run_paired_bootstrap(
            base_name="val_k4_a0.6",
            base_preds=val_sweep_results["k4_a0.6"]["predictions"],
            cand_name="val_k6_a1.2",
            cand_preds=val_sweep_results["k6_a1.2"]["predictions"],
            refs=val_sweep_results["k4_a0.6"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "test_beam4_vs_greedy": run_paired_bootstrap(
            base_name="test_k1_greedy",
            base_preds=test_confirm_results["k1_greedy"]["predictions"],
            cand_name="test_k4_a0.6",
            cand_preds=test_confirm_results["k4_a0.6"]["predictions"],
            refs=test_confirm_results["k1_greedy"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
        "test_k6a12_vs_k4a06": run_paired_bootstrap(
            base_name="test_k4_a0.6",
            base_preds=test_confirm_results["k4_a0.6"]["predictions"],
            cand_name="test_k6_a1.2",
            cand_preds=test_confirm_results["k6_a1.2"]["predictions"],
            refs=test_confirm_results["k4_a0.6"]["references"],
            n_samples=n_bootstrap,
            seed=bootstrap_seed,
        ),
    }

    table9 = {
        "val_sweep": {tag: _strip(r) for tag, r in val_sweep_results.items()},
        "test_confirmation": {tag: _strip(r) for tag, r in test_confirm_results.items()},
        "significance": table9_sig,
    }

    # 4. Table 10: Length Buckets on tst2013 (reusing cached .txt files only)
    print("[Bang 10] Dang tinh hieu nang theo 4 nhom do dai cau tren tst2013 (doc tu cache)...", flush=True)
    lstm_test_beam = get_or_run_prediction(
        model_key="baseline_lstm",
        split="test",
        strategy="beam",
        beam_size=4,
        length_penalty=0.6,
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        force=False,
        compute_ppl=False,
        model_cache=active_cache,
    )
    lstm_test_greedy = get_or_run_prediction(
        model_key="baseline_lstm",
        split="test",
        strategy="greedy",
        beam_size=1,
        length_penalty=0.0,
        output_dir=output_dir,
        data_dir=data_dir,
        checkpoints_dir=checkpoints_dir,
        device=torch_device,
        force=False,
        compute_ppl=False,
        model_cache=active_cache,
    )

    bucket_inputs = [
        ("Bi-LSTM Beam (k=4,a=0.6)", lstm_test_beam),
        ("Pre-LN Beam (k=4,a=0.6)", eval_records["transformer_preln"]["test_beam"]),
        ("#1b Ctrl Post-LN Beam (k=4,a=0.6)", eval_records["transformer_ablation_postln"]["test_beam"]),
        ("#2 Single-Head h=1 Beam (k=4,a=0.6)", eval_records["transformer_ablation_heads1"]["test_beam"]),
        ("#3 Shallow 2L Beam (k=4,a=0.6)", eval_records["transformer_ablation_layers2"]["test_beam"]),
        ("#4 Pre-LN Beam (k=6,a=1.2)", test_confirm_results["k6_a1.2"]),
        ("Bi-LSTM Greedy (k=1)", lstm_test_greedy),
        ("Pre-LN Greedy (k=1)", eval_records["transformer_preln"]["test_greedy"]),
        ("#1b Ctrl Post-LN Greedy (k=1)", eval_records["transformer_ablation_postln"]["test_greedy"]),
        ("#2 Single-Head h=1 Greedy (k=1)", eval_records["transformer_ablation_heads1"]["test_greedy"]),
        ("#3 Shallow 2L Greedy (k=1)", eval_records["transformer_ablation_layers2"]["test_greedy"]),
    ]
    table10: dict[str, Any] = {}
    for label, res in bucket_inputs:
        table10[label] = {
            "overall_bleu": res["bleu"],
            "overall_bp": res["brevity_penalty"],
            "buckets": compute_length_buckets(res["src_lines"], res["predictions"], res["references"]),
        }

    payload = {
        "stage": "ablations",
        "table7_architecture_ablations": table7,
        "table8_postln_and_heads": table8,
        "table9_decoding_sweep": table9,
        "table10_length_buckets": table10,
    }
    _write_json(output_dir / "stage_ablations.json", payload)
    return payload
