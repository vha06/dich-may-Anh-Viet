"""CLI checkpoint evaluation script for Greedy and Beam Search SacreBLEU scoring."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from scripts.train import build_model_from_config, load_config, resolve_device
from src.data.dataset import TranslationDataset, create_dataloader
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, PAD_ID, load_tokenizer
from src.evaluation.decode import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_LENGTH_PENALTY,
    translate_dataloader,
)
from src.evaluation.metrics import DEFAULT_TOKENIZE, compute_corpus_bleu
from src.training import TranslationLoss, build_forward_adapter, compute_perplexity

_LENGTH_BUCKET_ORDER = ("1-10", "11-20", "21-35", ">35")


def _resolve_eval_paths_and_defaults(cfg: dict[str, Any], split: str) -> dict[str, Any]:
    """Resolve split paths, tokenizer paths, and eval defaults across Hà and Hưng YAML schemas."""
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})
    dec_cfg = cfg.get("decoding", {})
    exp_cfg = cfg.get("experiment", {})
    log_cfg = cfg.get("logging", {})

    tok_type = str(data_cfg.get("tokenizer_type", "bpe"))
    if "src_tokenizer" in data_cfg and "tgt_tokenizer" in data_cfg:
        src_tok_path = Path(data_cfg["src_tokenizer"])
        tgt_tok_path = Path(data_cfg["tgt_tokenizer"])
    else:
        tokenizer_dir = Path(data_cfg["tokenizer_dir"])
        src_tok_path = tokenizer_dir / f"{tok_type}_en.json"
        tgt_tok_path = tokenizer_dir / f"{tok_type}_vi.json"

    if f"{split}_src" in data_cfg and f"{split}_tgt" in data_cfg:
        src_path = Path(data_cfg[f"{split}_src"])
        tgt_path = Path(data_cfg[f"{split}_tgt"])
    elif f"{split}_en" in data_cfg and f"{split}_vi" in data_cfg:
        src_path = Path(data_cfg[f"{split}_en"])
        tgt_path = Path(data_cfg[f"{split}_vi"])
    else:
        proc_dir = Path(data_cfg["processed_dir"])
        src_path = proc_dir / f"{split}.en"
        tgt_path = proc_dir / f"{split}.vi"

    experiment_name = str(
        exp_cfg.get("name") or log_cfg.get("wandb_run_name") or "unknown"
    )
    beam_size = int(
        train_cfg.get("test_beam_size", dec_cfg.get("beam_size", DEFAULT_BEAM_SIZE))
    )
    length_penalty = float(
        train_cfg.get(
            "test_length_penalty",
            dec_cfg.get("length_penalty", DEFAULT_LENGTH_PENALTY),
        )
    )
    max_len = int(dec_cfg.get("max_len", data_cfg.get("max_len", DEFAULT_MAX_SEQ_LEN)))
    batch_size = int(data_cfg.get("batch_size", 64))

    return {
        "experiment_name": experiment_name,
        "tok_type": tok_type,
        "src_tok_path": src_tok_path,
        "tgt_tok_path": tgt_tok_path,
        "src_path": src_path,
        "tgt_path": tgt_path,
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "max_len": max_len,
        "batch_size": batch_size,
    }


def compute_length_bucket_metrics(
    src_lines: Sequence[str],
    predictions: Sequence[str],
    references: Sequence[str],
    tokenize: str = DEFAULT_TOKENIZE,
) -> dict[str, dict[str, Any]]:
    """Compute SacreBLEU grouped by source word-count buckets (1-10, 11-20, 21-35, >35)."""
    buckets: dict[str, tuple[list[str], list[str]]] = {
        key: ([], []) for key in _LENGTH_BUCKET_ORDER
    }
    for src, pred, ref in zip(src_lines, predictions, references):
        n_words = len(src.split())
        if n_words <= 10:
            key = "1-10"
        elif n_words <= 20:
            key = "11-20"
        elif n_words <= 35:
            key = "21-35"
        else:
            key = ">35"
        buckets[key][0].append(pred)
        buckets[key][1].append(ref)

    total = len(src_lines)
    summary: dict[str, dict[str, Any]] = {}
    for key in _LENGTH_BUCKET_ORDER:
        b_preds, b_refs = buckets[key]
        if not b_preds:
            summary[key] = {
                "num_sentences": 0,
                "ratio": 0.0,
                "bleu": None,
                "precisions": None,
                "brevity_penalty": None,
            }
            continue
        metrics = compute_corpus_bleu(b_preds, b_refs, tokenize=tokenize)
        summary[key] = {
            "num_sentences": len(b_preds),
            "ratio": round(len(b_preds) / max(total, 1), 4),
            "bleu": metrics["bleu"],
            "precisions": metrics["precisions"],
            "brevity_penalty": metrics["brevity_penalty"],
        }
    return summary


def _compute_unsmoothed_eval_loss(
    model: torch.nn.Module,
    dataloader: Any,
    device: torch.device,
    pad_id: int = PAD_ID,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Compute token-weighted unsmoothed Cross-Entropy loss and Perplexity on a split."""
    eval_loss_fn = TranslationLoss(pad_id=pad_id, label_smoothing=0.0)
    forward_fn = build_forward_adapter(model, pad_id=pad_id)

    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for batch_idx, raw_batch in enumerate(dataloader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                batch = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items()}
                logits = forward_fn(model, batch, 1.0)
                loss, batch_tokens = eval_loss_fn(logits, batch["tgt_output_ids"])
                total_loss_sum += float(loss.item()) * batch_tokens
                total_tokens += batch_tokens
    finally:
        model.train(was_training)

    avg_loss = total_loss_sum / max(total_tokens, 1)
    return round(avg_loss, 4), round(compute_perplexity(avg_loss), 4)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split: str = "test",
    strategy: str | None = None,
    beam_size: int | None = None,
    length_penalty: float | None = None,
    max_len: int | None = None,
    batch_size: int | None = None,
    device: str = "auto",
    output_path: str | Path | None = None,
    max_batches: int | None = None,
    config_path: str | Path | None = None,
    suppress_unk: bool = False,
    compute_loss: bool = True,
) -> dict[str, Any]:
    """Load a saved checkpoint, translate val/test split, compute SacreBLEU & PPL, and export JSON."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {ckpt_path}")
    if split not in ("val", "test"):
        raise ValueError(f"split phai la 'val' hoac 'test', nhan {split!r}")

    torch_device = resolve_device(device)
    payload = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    cfg = load_config(config_path) if config_path is not None else payload["config"]
    resolved_cfg = _resolve_eval_paths_and_defaults(cfg, split)

    resolved_strategy = strategy or "beam"
    resolved_beam = (
        beam_size if beam_size is not None else resolved_cfg["beam_size"]
    )
    resolved_lp = (
        length_penalty
        if length_penalty is not None
        else resolved_cfg["length_penalty"]
    )
    resolved_max_len = (
        max_len if max_len is not None else resolved_cfg["max_len"]
    )
    resolved_batch_size = (
        batch_size if batch_size is not None else resolved_cfg["batch_size"]
    )

    tok_type = resolved_cfg["tok_type"]
    src_tok = load_tokenizer(resolved_cfg["src_tok_path"], tokenizer_type=tok_type)
    tgt_tok = load_tokenizer(resolved_cfg["tgt_tok_path"], tokenizer_type=tok_type)

    dataset = TranslationDataset(
        src_path=resolved_cfg["src_path"],
        tgt_path=resolved_cfg["tgt_path"],
        src_tokenizer=src_tok,
        tgt_tokenizer=tgt_tok,
        max_len=resolved_max_len,
        pre_tokenize=True,
    )
    loader = create_dataloader(
        dataset,
        batch_size=resolved_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(torch_device.type == "cuda"),
    )

    model = build_model_from_config(cfg).to(torch_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    if compute_loss:
        eval_loss, eval_ppl = _compute_unsmoothed_eval_loss(
            model=model,
            dataloader=loader,
            device=torch_device,
            pad_id=tgt_tok.pad_id,
            max_batches=max_batches,
        )
    else:
        eval_loss, eval_ppl = None, None

    start_time = time.perf_counter()
    res = translate_dataloader(
        model=model,
        dataloader=loader,
        tgt_tokenizer=tgt_tok,
        strategy=resolved_strategy,
        beam_size=resolved_beam,
        length_penalty=resolved_lp,
        max_len=resolved_max_len,
        device=torch_device,
        max_batches=max_batches,
        suppress_unk=suppress_unk,
    )
    elapsed_sec = round(time.perf_counter() - start_time, 2)
    speed = round(res["num_sentences"] / max(elapsed_sec, 1e-6), 2)

    examples = [
        {
            "index": idx,
            "src": dataset.src_lines[idx],
            "prediction": res["predictions"][idx],
            "reference": res["references"][idx],
        }
        for idx in range(res["num_sentences"])
    ]
    length_buckets = compute_length_bucket_metrics(
        src_lines=dataset.src_lines[: res["num_sentences"]],
        predictions=res["predictions"],
        references=res["references"],
        tokenize=res["metrics"].get("signature", DEFAULT_TOKENIZE).split("tok:")[1].split("|")[0]
        if "tok:" in res["metrics"].get("signature", "")
        else DEFAULT_TOKENIZE,
    )

    report: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(payload.get("epoch", 0)),
        "experiment_name": resolved_cfg["experiment_name"],
        "split": split,
        "strategy": resolved_strategy,
        "beam_size": resolved_beam if resolved_strategy == "beam" else 1,
        "length_penalty": resolved_lp if resolved_strategy == "beam" else 0.0,
        "suppress_unk": suppress_unk,
        "device": str(torch_device),
        "num_sentences": res["num_sentences"],
        "elapsed_sec": elapsed_sec,
        "sentences_per_sec": speed,
        "loss": eval_loss,
        "ppl": eval_ppl,
        "bleu": res["bleu"],
        "metrics": res["metrics"],
        "length_buckets": length_buckets,
        "translations": examples,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Danh gia checkpoint NMT tren tap val/test bang Greedy hoac Beam Search"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Duong dan file checkpoint (.pt), vi du checkpoints/baseline_lstm/best_model.pt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="File YAML cau hinh tuy chon (mac dinh doc tu config luu trong checkpoint)",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test", "both"],
        default="test",
        help="Tap danh gia: val | test | both (mac dinh: test)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["greedy", "beam"],
        default="beam",
        help="Chien luoc giai ma (mac dinh: beam)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="So nhanh Beam (mac dinh doc tu config trong checkpoint, hoac 4)",
    )
    parser.add_argument(
        "--length-penalty",
        type=float,
        default=None,
        help="He so phat do dai alpha (mac dinh doc tu config, hoac 0.6)",
    )
    parser.add_argument(
        "--suppress-unk",
        action="store_true",
        help="Chan sinh token <unk> (-inf) dong nhat trong luc giai ma",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size suy luan",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiet bi: auto | cpu | cuda",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Duong dan file JSON xuat ket qua dich (phuc vu Phan tich loi Tuan 5)",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Gioi han so batch danh gia (dung khi test nhanh)",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    splits = ["val", "test"] if args.split == "both" else [args.split]

    for sp in splits:
        if args.output is None:
            exp_dir = Path("outputs") / args.checkpoint.parent.name
            out_file = exp_dir / f"eval_{sp}_{args.strategy}.json"
        elif args.split == "both":
            out_file = args.output.with_name(
                f"{args.output.stem}_{sp}{args.output.suffix}"
            )
        else:
            out_file = args.output

        report = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            split=sp,
            strategy=args.strategy,
            beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            batch_size=args.batch_size,
            device=args.device,
            output_path=out_file,
            max_batches=args.max_batches,
            config_path=args.config,
            suppress_unk=args.suppress_unk,
        )

        m = report["metrics"]
        print(f"=== Ket qua Danh gia [{report['experiment_name']}] tren tap {report['split']} ===")
        print(
            f"  - Checkpoint : {report['checkpoint']} (epoch {report['checkpoint_epoch']})\n"
            f"  - Giai ma    : strategy={report['strategy']} | beam_size={report['beam_size']} | "
            f"alpha={report['length_penalty']} | suppress_unk={report['suppress_unk']} | device={report['device']}\n"
            f"  - Loss / PPL : {report['loss']:.4f} / {report['ppl']:.2f} (unsmoothed)\n"
            f"  - SacreBLEU  : {report['bleu']:.2f} | precisions={m['precisions']} | "
            f"BP={m['brevity_penalty']:.4f}\n"
            f"  - Signature  : {m['signature']}\n"
            f"  - Toc do     : {report['num_sentences']} cau trong {report['elapsed_sec']}s "
            f"({report['sentences_per_sec']} cau/giay)"
        )
        bucket_parts = [
            f"{k}: {v['bleu']:.2f} ({v['num_sentences']})"
            if v["bleu"] is not None
            else f"{k}: N/A (0)"
            for k, v in report["length_buckets"].items()
        ]
        print("  - Theo do dai: " + " | ".join(bucket_parts))
        print(f"  - Da luu JSON: {out_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
