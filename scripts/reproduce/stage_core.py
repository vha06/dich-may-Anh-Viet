"""Stage `core`: reproduce Table 2 (Data & BPE), Table 3 (Model footprints), and Table 4 (Main results)."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from scripts.reproduce.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    _write_json,
    count_model_parameters,
    ensure_prerequisites,
    get_or_run_prediction,
    load_tokenizers_from_dir,
    resolve_model_paths,
    run_paired_bootstrap,
)
from scripts.train import build_model_from_config, load_config, resolve_device
from src.data.preprocess import DEFAULT_MAX_WORDS, clean_text, compute_length_stats, read_lines
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, BaseTokenizer

CORE_SPLIT_STRATEGIES: tuple[tuple[str, str, int, float], ...] = (
    ("val", "greedy", 1, 0.0),
    ("val", "beam", 4, 0.6),
    ("test", "greedy", 1, 0.0),
    ("test", "beam", 4, 0.6),
)


def _compute_bpe_language_split_stats(
    tokenizer: BaseTokenizer,
    lines: list[str],
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> dict[str, Any]:
    """Compute exact BPE token stats, fertility, coverage@128, unk rate, and roundtrip."""
    if not lines:
        return {}

    total_words = 0
    total_content = 0
    total_with_spec = 0
    total_unks = 0
    covered = 0
    truncated = 0
    exact_roundtrip = 0
    with_spec_lengths: list[int] = []

    for line in lines:
        total_words += len(line.split())
        ids = tokenizer.encode(line, add_special_tokens=False)
        n_content = len(ids)
        n_spec = n_content + 2
        total_content += n_content
        total_with_spec += n_spec
        with_spec_lengths.append(n_spec)
        total_unks += sum(1 for tid in ids if tid == tokenizer.unk_id)

        if n_spec <= max_seq_len:
            covered += 1
        else:
            truncated += 1

        if tokenizer.decode(ids, skip_special_tokens=True) == line:
            exact_roundtrip += 1

    n = len(lines)
    return {
        "num_sentences": n,
        "total_words": total_words,
        "total_content_tokens": total_content,
        "mean_bpe_content": round(total_content / n, 2),
        "mean_bpe_with_specials": round(total_with_spec / n, 2),
        "median_bpe_with_specials": round(float(statistics.median(with_spec_lengths)), 2),
        "max_bpe_with_specials": max(with_spec_lengths),
        "subword_fertility": round(total_content / max(total_words, 1), 4),
        "coverage_at_128_pct": round(100.0 * covered / n, 2),
        "truncated_at_128": truncated,
        "unk_count": total_unks,
        "unk_rate_pct": round(100.0 * total_unks / max(total_content, 1), 4),
        "exact_roundtrip_pct": round(100.0 * exact_roundtrip / n, 2),
    }


def _simulate_train_filtering(
    raw_en_path: Path,
    raw_vi_path: Path,
    max_words: int = DEFAULT_MAX_WORDS,
) -> dict[str, int]:
    """Recompute raw->processed train filtering counts without writing to disk."""
    raw_en = read_lines(raw_en_path)
    raw_vi = read_lines(raw_vi_path)
    if len(raw_en) != len(raw_vi):
        raise ValueError(f"So dong raw train khong khop: {len(raw_en)} vs {len(raw_vi)}")

    seen_pairs: set[tuple[str, str]] = set()
    dropped_empty = 0
    dropped_too_long = 0
    dropped_duplicate = 0
    kept = 0

    for s_raw, t_raw in zip(raw_en, raw_vi):
        s_clean = clean_text(s_raw)
        t_clean = clean_text(t_raw)
        if not s_clean or not t_clean:
            dropped_empty += 1
            continue
        if len(s_clean.split()) > max_words or len(t_clean.split()) > max_words:
            dropped_too_long += 1
            continue
        pair = (s_clean, t_clean)
        if pair in seen_pairs:
            dropped_duplicate += 1
            continue
        seen_pairs.add(pair)
        kept += 1

    return {
        "raw_total": len(raw_en),
        "kept": kept,
        "dropped_total": len(raw_en) - kept,
        "dropped_empty": dropped_empty,
        "dropped_too_long": dropped_too_long,
        "dropped_duplicate": dropped_duplicate,
    }


def compute_table2_data_and_bpe_stats(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Recompute Table 2 & Section 4.1 stats directly from raw/processed text and BPE files."""
    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    proc_dir = data_dir / "processed"
    raw_dir = data_dir / "raw"

    raw_train_en = raw_dir / "train.en"
    raw_train_vi = raw_dir / "train.vi"
    filtering: dict[str, Any] | None = None
    if raw_train_en.exists() and raw_train_vi.exists():
        filtering = _simulate_train_filtering(raw_train_en, raw_train_vi, max_words=DEFAULT_MAX_WORDS)
        raw_val_en = raw_dir / "tst2012.en"
        raw_test_en = raw_dir / "tst2013.en"
        filtering["raw_val_count"] = len(read_lines(raw_val_en)) if raw_val_en.exists() else None
        filtering["raw_test_count"] = len(read_lines(raw_test_en)) if raw_test_en.exists() else None

    splits_out: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        en_lines = read_lines(proc_dir / f"{split}.en")
        vi_lines = read_lines(proc_dir / f"{split}.vi")
        if len(en_lines) != len(vi_lines):
            raise ValueError(f"So dong {split} khong khop: {len(en_lines)} vs {len(vi_lines)}")

        en_words = compute_length_stats(en_lines)
        vi_words = compute_length_stats(vi_lines)
        en_bpe = _compute_bpe_language_split_stats(src_tok, en_lines)
        vi_bpe = _compute_bpe_language_split_stats(tgt_tok, vi_lines)

        splits_out[split] = {
            "num_pairs": len(en_lines),
            "words": {
                "en": en_words,
                "vi": vi_words,
                "vi_en_ratio": round(vi_words["mean"] / max(en_words["mean"], 1e-6), 4),
            },
            "bpe": {
                "en": en_bpe,
                "vi": vi_bpe,
            },
        }

    return {
        "vocab_size": {"en": src_tok.vocab_size, "vi": tgt_tok.vocab_size},
        "max_seq_len": DEFAULT_MAX_SEQ_LEN,
        "filtering": filtering,
        "splits": splits_out,
    }


def compute_table3_model_footprints(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
) -> dict[str, Any]:
    """Instantiate baseline_lstm and transformer_preln on CPU to report exact unique/tied params."""
    footprints: dict[str, Any] = {}
    for model_key in ("baseline_lstm", "transformer_preln"):
        spec, cfg_path, ckpt_path = resolve_model_paths(model_key, checkpoints_dir=checkpoints_dir)
        cfg = load_config(cfg_path)
        model = build_model_from_config(cfg)
        p_stats = count_model_parameters(model, checkpoint_path=ckpt_path)
        del model
        footprints[model_key] = {
            "label": spec.label,
            "config_path": str(cfg_path),
            "checkpoint_path": str(ckpt_path),
            **p_stats,
        }
    return footprints


def run_stage_core(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str = "auto",
    force: bool = False,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    model_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute Stage `core`: Table 2 (Data/BPE), Table 3 (Footprints), and Table 4 (Main eval)."""
    ensure_prerequisites(data_dir, checkpoints_dir, ("baseline_lstm", "transformer_preln"))
    print("\n==================== STAGE: CORE (Bang 2, 3, 4) ====================", flush=True)

    print("[Bang 2] Dang tinh lai thong ke du lieu & BPE tu data/...", flush=True)
    table2 = compute_table2_data_and_bpe_stats(data_dir=data_dir)
    if table2["filtering"]:
        f = table2["filtering"]
        print(
            f"  Raw train={f['raw_total']:,} -> Kept={f['kept']:,} "
            f"(empty={f['dropped_empty']}, >128={f['dropped_too_long']}, dup={f['dropped_duplicate']})",
            flush=True,
        )

    print("[Bang 3] Dang kiem tra tham so duy nhat & dung luong checkpoint...", flush=True)
    table3 = compute_table3_model_footprints(checkpoints_dir=checkpoints_dir)
    for k, info in table3.items():
        print(
            f"  {k}: unique={info['unique_trainable_params']:,} ({info['unique_params_millions']:.2f}M), "
            f"tied={info['tied_params']:,} ({info['tied_params_millions']:.2f}M), "
            f"size={info['checkpoint_size_mb']} MB",
            flush=True,
        )

    print("[Bang 4] Dang danh gia 4 cau hinh (val/test x Greedy/Beam) & Paired Bootstrap...", flush=True)
    torch_device = resolve_device(device)
    active_cache = model_cache if model_cache is not None else {}
    table4: dict[str, Any] = {}

    for split, strategy, beam_size, length_penalty in CORE_SPLIT_STRATEGIES:
        cfg_key = f"{split}_{strategy}"
        lstm_res = get_or_run_prediction(
            model_key="baseline_lstm",
            split=split,
            strategy=strategy,
            beam_size=beam_size,
            length_penalty=length_penalty,
            output_dir=output_dir,
            data_dir=data_dir,
            checkpoints_dir=checkpoints_dir,
            device=torch_device,
            force=force,
            compute_ppl=True,
            model_cache=active_cache,
        )
        tf_res = get_or_run_prediction(
            model_key="transformer_preln",
            split=split,
            strategy=strategy,
            beam_size=beam_size,
            length_penalty=length_penalty,
            output_dir=output_dir,
            data_dir=data_dir,
            checkpoints_dir=checkpoints_dir,
            device=torch_device,
            force=force,
            compute_ppl=True,
            model_cache=active_cache,
        )
        sig = run_paired_bootstrap(
            base_name="baseline_lstm",
            base_preds=lstm_res["predictions"],
            cand_name="transformer_preln",
            cand_preds=tf_res["predictions"],
            refs=lstm_res["references"],
            n_samples=n_samples if False else n_bootstrap,
            seed=bootstrap_seed,
        )

        # Strip raw prediction lists from summary JSON (stored in preds/*.txt)
        lstm_compact = {k: v for k, v in lstm_res.items() if k not in ("predictions", "references", "src_lines")}
        tf_compact = {k: v for k, v in tf_res.items() if k not in ("predictions", "references", "src_lines")}
        table4[cfg_key] = {
            "split": split,
            "strategy": strategy,
            "beam_size": beam_size,
            "length_penalty": length_penalty,
            "num_sentences": lstm_res["num_sentences"],
            "lstm": lstm_compact,
            "transformer": tf_compact,
            "significance": sig,
        }
        print(
            f"  [Paired Bootstrap {cfg_key}] BLEU: {lstm_compact['bleu']:.2f} vs {tf_compact['bleu']:.2f} "
            f"(Delta={sig['bleu']['delta']:+.2f}, p={sig['bleu']['p_value']:.4f}) | "
            f"chrF2++: {lstm_compact['chrf2pp']:.2f} vs {tf_compact['chrf2pp']:.2f} "
            f"(p={sig['chrf2pp']['p_value']:.4f})",
            flush=True,
        )

    payload = {
        "stage": "core",
        "table2_data_and_bpe": table2,
        "table3_model_footprints": table3,
        "table4_main_comparison": table4,
    }
    _write_json(output_dir / "stage_core.json", payload)
    return payload
