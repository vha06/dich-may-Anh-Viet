"""Shared model registry, locked scoring protocol, and prediction caching helpers."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest
import torch
import torch.nn as nn

from scripts.train import build_model_from_config, load_config, resolve_device
from src.data.dataset import TranslationDataset, create_dataloader
from src.data.preprocess import read_lines
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, PAD_ID, BaseTokenizer, load_tokenizer
from src.evaluation.decode import translate_dataloader
from src.evaluation.metrics import DEFAULT_TOKENIZE, compute_corpus_bleu, compute_sentence_bleu
from src.training import TranslationLoss, build_forward_adapter, compute_perplexity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "reproduce"

SACREBLEU_TOKENIZE = DEFAULT_TOKENIZE
EXPECTED_SACREBLEU_VERSION = "2.6.0"
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 12345

EXPECTED_SPLIT_COUNTS = {"val": 1553, "test": 1268}
BUCKET_ORDER: tuple[str, ...] = ("1-10", "11-20", "21-35", ">35")


@dataclass(frozen=True)
class ModelSpec:
    """Canonical specification for one model checkpoint and its YAML config."""

    key: str
    label: str
    config_relpath: str
    checkpoint_relpath: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "baseline_lstm": ModelSpec(
        key="baseline_lstm",
        label="Seq2Seq Bi-LSTM + Luong Attention",
        config_relpath="configs/baseline_lstm.yaml",
        checkpoint_relpath="hung_baseline_lstm/baseline_lstm_best.pt",
    ),
    "transformer_preln": ModelSpec(
        key="transformer_preln",
        label="Transformer Pre-LN (4L/4H)",
        config_relpath="configs/transformer_small_preln.yaml",
        checkpoint_relpath="transformer_small_preln/best_model.pt",
    ),
    "transformer_postln_collapse": ModelSpec(
        key="transformer_postln_collapse",
        label="Post-LN goc (Collapse E8)",
        config_relpath="configs/transformer_small.yaml",
        checkpoint_relpath="transformer_small_postln_collapse/best_model.pt",
    ),
    "transformer_ablation_postln": ModelSpec(
        key="transformer_ablation_postln",
        label="Controlled Post-LN (Ablation #1)",
        config_relpath="configs/ablation/transformer_ablation_postln.yaml",
        checkpoint_relpath="ablation/postln/best_model.pt",
    ),
    "transformer_ablation_heads1": ModelSpec(
        key="transformer_ablation_heads1",
        label="Single-Head h=1 (Ablation #2)",
        config_relpath="configs/ablation/transformer_ablation_heads1.yaml",
        checkpoint_relpath="ablation/heads1/best_model.pt",
    ),
    "transformer_ablation_layers2": ModelSpec(
        key="transformer_ablation_layers2",
        label="Shallow 2L/2L (Ablation #3)",
        config_relpath="configs/ablation/transformer_ablation_layers2.yaml",
        checkpoint_relpath="ablation/layers2/best_model.pt",
    ),
}


def decode_tag(strategy: str, beam_size: int = 4, length_penalty: float = 0.6) -> str:
    """Return canonical filename tag for a decoding strategy."""
    if strategy == "greedy":
        return "greedy"
    return f"beam_k{int(beam_size)}_a{float(length_penalty):.1f}"


def pred_txt_path(
    output_dir: Path,
    model_key: str,
    split: str,
    strategy: str,
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> Path:
    """Path to plain-text cached translations (`preds/<model>_<split>_<decode>.txt`)."""
    tag = decode_tag(strategy, beam_size=beam_size, length_penalty=length_penalty)
    return output_dir / "preds" / f"{model_key}_{split}_{tag}.txt"


def cache_json_path(
    output_dir: Path,
    model_key: str,
    split: str,
    strategy: str,
    beam_size: int = 4,
    length_penalty: float = 0.6,
) -> Path:
    """Path to structured evaluation metadata (`cache/<model>_<split>_<decode>.json`)."""
    tag = decode_tag(strategy, beam_size=beam_size, length_penalty=length_penalty)
    return output_dir / "cache" / f"{model_key}_{split}_{tag}.json"


def resolve_model_paths(
    model_key: str,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
) -> tuple[ModelSpec, Path, Path]:
    """Return `(ModelSpec, config_path, checkpoint_path)` anchored to repo/checkpoints dir."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Model key khong hop le: {model_key!r}")
    spec = MODEL_REGISTRY[model_key]
    cfg_path = REPO_ROOT / spec.config_relpath
    ckpt_path = checkpoints_dir / spec.checkpoint_relpath
    if model_key == "baseline_lstm" and not ckpt_path.exists():
        fallback = checkpoints_dir / "baseline_lstm" / "baseline_lstm_best.pt"
        if fallback.exists():
            ckpt_path = fallback
    return spec, cfg_path, ckpt_path


def ensure_prerequisites(
    data_dir: Path,
    checkpoints_dir: Path,
    required_models: Sequence[str],
) -> None:
    """Validate that required processed data, BPE tokenizers, and checkpoints exist."""
    missing_data: list[Path] = []
    for sub, names in (
        ("processed", ("train.en", "train.vi", "val.en", "val.vi", "test.en", "test.vi")),
        ("tokenizer", ("bpe_en.json", "bpe_vi.json")),
    ):
        for name in names:
            p = data_dir / sub / name
            if not p.exists():
                missing_data.append(p)
    if missing_data:
        sample = ", ".join(str(p) for p in missing_data[:4])
        raise FileNotFoundError(
            f"Thieu du lieu dau vao ({sample}...). Hay chay: python scripts/download_data.py"
        )

    missing_models: list[str] = []
    for key in required_models:
        _, _, ckpt_path = resolve_model_paths(key, checkpoints_dir=checkpoints_dir)
        if not ckpt_path.exists():
            missing_models.append(f"{key} -> {ckpt_path}")
    if missing_models:
        raise FileNotFoundError(
            "Thieu checkpoint mo hinh:\n  - "
            + "\n  - ".join(missing_models)
            + "\nHay chay: python scripts/download_models.py"
        )


def count_model_parameters(
    model: nn.Module,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Count unique trainable parameters cleanly (deduplicating tied weights)."""
    unique_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    unique_total = sum(p.numel() for p in model.parameters())
    state_dict_raw = sum(v.numel() for v in model.state_dict().values())
    tied_params = max(0, state_dict_raw - unique_total)

    ckpt_bytes = int(checkpoint_path.stat().st_size) if checkpoint_path and checkpoint_path.exists() else None
    ckpt_mb = round(ckpt_bytes / (1024 ** 2), 2) if ckpt_bytes is not None else None

    return {
        "unique_trainable_params": int(unique_trainable),
        "unique_total_params": int(unique_total),
        "unique_params_millions": round(unique_trainable / 1e6, 2),
        "state_dict_raw_params": int(state_dict_raw),
        "tied_params": int(tied_params),
        "tied_params_millions": round(tied_params / 1e6, 2),
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_size_mb": ckpt_mb,
    }


def load_tokenizers_from_dir(data_dir: Path) -> tuple[BaseTokenizer, BaseTokenizer]:
    """Load English and Vietnamese BPE tokenizers from `<data_dir>/tokenizer/`."""
    tok_dir = data_dir / "tokenizer"
    return (
        load_tokenizer(tok_dir / "bpe_en.json", tokenizer_type="bpe"),
        load_tokenizer(tok_dir / "bpe_vi.json", tokenizer_type="bpe"),
    )


def load_split_texts(data_dir: Path, split: str) -> tuple[list[str], list[str]]:
    """Read processed source/target lines for `val` or `test`."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split phai la 'train', 'val' hoac 'test', nhan {split!r}")
    proc_dir = data_dir / "processed"
    return read_lines(proc_dir / f"{split}.en"), read_lines(proc_dir / f"{split}.vi")


def build_split_dataloader(
    data_dir: Path,
    split: str,
    src_tok: BaseTokenizer,
    tgt_tok: BaseTokenizer,
    batch_size: int,
    max_len: int = DEFAULT_MAX_SEQ_LEN,
    pin_memory: bool = False,
) -> tuple[TranslationDataset, Any]:
    """Build deterministic non-shuffled DataLoader for `val` or `test`."""
    proc_dir = data_dir / "processed"
    dataset = TranslationDataset(
        src_path=proc_dir / f"{split}.en",
        tgt_path=proc_dir / f"{split}.vi",
        src_tokenizer=src_tok,
        tgt_tokenizer=tgt_tok,
        max_len=max_len,
        pre_tokenize=True,
    )
    loader = create_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return dataset, loader


def load_model_for_eval(
    model_key: str,
    device: torch.device,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    model_cache: dict[str, tuple[nn.Module, dict[str, Any], int]] | None = None,
) -> tuple[nn.Module, dict[str, Any], int]:
    """Load checkpoint & build model in eval mode, caching in memory by model_key."""
    if model_cache is not None and model_key in model_cache:
        return model_cache[model_key]

    _, cfg_path, ckpt_path = resolve_model_paths(model_key, checkpoints_dir=checkpoints_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = load_config(cfg_path) if cfg_path.exists() else payload["config"]
    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    epoch = int(payload.get("epoch", 0))

    bundle = (model, cfg, epoch)
    if model_cache is not None:
        model_cache[model_key] = bundle
    return bundle


def compute_unsmoothed_ppl(
    model: nn.Module,
    dataloader: Any,
    device: torch.device,
    pad_id: int = PAD_ID,
) -> tuple[float, float]:
    """Compute token-weighted Cross-Entropy loss (eps=0.0) and Perplexity."""
    eval_loss_fn = TranslationLoss(pad_id=pad_id, label_smoothing=0.0)
    forward_fn = build_forward_adapter(model, pad_id=pad_id)

    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for raw_batch in dataloader:
                batch = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items()}
                logits = forward_fn(model, batch, 1.0)
                loss, batch_tokens = eval_loss_fn(logits, batch["tgt_output_ids"])
                total_loss_sum += float(loss.item()) * batch_tokens
                total_tokens += batch_tokens
    finally:
        model.train(was_training)

    avg_loss = total_loss_sum / max(total_tokens, 1)
    return round(avg_loss, 4), round(compute_perplexity(avg_loss), 4)


def score_predictions(preds: Sequence[str], refs: Sequence[str]) -> dict[str, Any]:
    """Compute SacreBLEU (tok:13a) and chrF2++ using locked scoring protocol."""
    bleu_res = compute_corpus_bleu(preds, refs, tokenize=SACREBLEU_TOKENIZE)
    chrf_metric = CHRF(word_order=2)
    chrf_res = chrf_metric.corpus_score(
        [" ".join(str(p).strip().split()) for p in preds],
        [[" ".join(str(r).strip().split()) for r in refs]],
    )
    return {
        "bleu": round(float(bleu_res["bleu"]), 2),
        "bleu_exact": round(float(bleu_res["bleu_exact"]), 4),
        "chrf2pp": round(float(chrf_res.score), 2),
        "chrf2pp_exact": round(float(chrf_res.score), 4),
        "precisions": list(bleu_res["precisions"]),
        "brevity_penalty": float(bleu_res["brevity_penalty"]),
        "length_ratio": float(bleu_res["length_ratio"]),
        "sys_len": int(bleu_res["sys_len"]),
        "ref_len": int(bleu_res["ref_len"]),
        "signature": str(bleu_res["signature"]),
        "sacrebleu_version": str(sacrebleu.__version__),
    }


def run_paired_bootstrap(
    *,
    base_name: str,
    base_preds: Sequence[str],
    cand_name: str,
    cand_preds: Sequence[str],
    refs: Sequence[str],
    n_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run deterministic Paired Bootstrap resampling (N=1000, fixed SACREBLEU_SEED)."""
    if len(base_preds) != len(cand_preds) or len(base_preds) != len(refs):
        raise ValueError(
            f"Do dai khong khop khi Paired Bootstrap: {len(base_preds)} vs {len(cand_preds)} vs {len(refs)}"
        )

    prev_seed = os.environ.get("SACREBLEU_SEED")
    os.environ["SACREBLEU_SEED"] = str(seed)
    try:
        bleu_metric = BLEU(tokenize=SACREBLEU_TOKENIZE)
        chrf_metric = CHRF(word_order=2)
        paired = PairedTest(
            named_systems=[(base_name, list(base_preds)), (cand_name, list(cand_preds))],
            metrics={"BLEU": bleu_metric, "chrF2++": chrf_metric},
            references=[list(refs)],
            test_type="bs",
            n_samples=int(n_samples),
            n_jobs=1,
        )
        _, sig_results = paired()
    finally:
        if prev_seed is None:
            os.environ.pop("SACREBLEU_SEED", None)
        else:
            os.environ["SACREBLEU_SEED"] = prev_seed

    b_base, b_cand = sig_results["BLEU"]
    c_base, c_cand = sig_results["chrF2++"]

    return {
        "base_name": base_name,
        "cand_name": cand_name,
        "n_bootstrap": int(n_samples),
        "seed": int(seed),
        "bleu": {
            "base_score": round(float(b_base.score), 2),
            "base_mean": round(float(b_base.mean), 2),
            "base_ci95": round(float(b_base.ci), 2),
            "cand_score": round(float(b_cand.score), 2),
            "cand_mean": round(float(b_cand.mean), 2),
            "cand_ci95": round(float(b_cand.ci), 2),
            "delta": round(float(b_cand.score - b_base.score), 2),
            "p_value": round(float(b_cand.p_value), 4),
            "significant_005": bool(float(b_cand.p_value) < 0.05),
        },
        "chrf2pp": {
            "base_score": round(float(c_base.score), 2),
            "base_mean": round(float(c_base.mean), 2),
            "base_ci95": round(float(c_base.ci), 2),
            "cand_score": round(float(c_cand.score), 2),
            "cand_mean": round(float(c_cand.mean), 2),
            "cand_ci95": round(float(c_cand.ci), 2),
            "delta": round(float(c_cand.score - c_base.score), 2),
            "p_value": round(float(c_cand.p_value), 4),
            "significant_005": bool(float(c_cand.p_value) < 0.05),
        },
    }


def compute_length_buckets(
    src_lines: Sequence[str],
    preds: Sequence[str],
    refs: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Group sentences by source word length (`1-10`, `11-20`, `21-35`, `>35`) and score each bucket."""
    grouped: dict[str, tuple[list[str], list[str]]] = {b: ([], []) for b in BUCKET_ORDER}
    for src, pred, ref in zip(src_lines, preds, refs):
        n_words = len(src.split())
        if n_words <= 10:
            bucket = "1-10"
        elif n_words <= 20:
            bucket = "11-20"
        elif n_words <= 35:
            bucket = "21-35"
        else:
            bucket = ">35"
        grouped[bucket][0].append(pred)
        grouped[bucket][1].append(ref)

    total = len(src_lines)
    out: dict[str, dict[str, Any]] = {}
    for bucket in BUCKET_ORDER:
        b_preds, b_refs = grouped[bucket]
        if not b_preds:
            out[bucket] = {
                "num_sentences": 0,
                "ratio": 0.0,
                "bleu": None,
                "chrf2pp": None,
                "brevity_penalty": None,
                "length_ratio": None,
            }
            continue
        metrics = score_predictions(b_preds, b_refs)
        out[bucket] = {
            "num_sentences": len(b_preds),
            "ratio": round(len(b_preds) / max(total, 1), 4),
            "bleu": metrics["bleu"],
            "chrf2pp": metrics["chrf2pp"],
            "brevity_penalty": metrics["brevity_penalty"],
            "length_ratio": metrics["length_ratio"],
        }
    return out


def score_sentence_bleu(prediction: str, reference: str) -> float:
    """Compute sentence-level SacreBLEU (0-100) using locked tok:13a."""
    res = compute_sentence_bleu(prediction, reference, tokenize=SACREBLEU_TOKENIZE)
    return round(float(res["bleu"]), 2)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def get_or_run_prediction(
    *,
    model_key: str,
    split: str,
    strategy: str,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    device: str | torch.device = "auto",
    force: bool = False,
    compute_ppl: bool = True,
    model_cache: dict[str, tuple[nn.Module, dict[str, Any], int]] | None = None,
) -> dict[str, Any]:
    """Load cached `.txt` predictions or decode with `translate_dataloader`, caching `.txt` + `.json`."""
    resolved_beam = 1 if strategy == "greedy" else int(beam_size)
    resolved_lp = 0.0 if strategy == "greedy" else float(length_penalty)

    txt_file = pred_txt_path(output_dir, model_key, split, strategy, resolved_beam, resolved_lp)
    meta_file = cache_json_path(output_dir, model_key, split, strategy, resolved_beam, resolved_lp)
    src_lines, ref_lines = load_split_texts(data_dir, split)
    expected_n = len(ref_lines)

    cached_meta: dict[str, Any] = _read_json(meta_file) if meta_file.exists() and not force else {}
    torch_device = resolve_device(device) if isinstance(device, str) else device

    if not force and txt_file.exists():
        preds = read_lines(txt_file)
        if len(preds) == expected_n:
            loss_val = cached_meta.get("loss")
            ppl_val = cached_meta.get("ppl")
            ckpt_epoch = cached_meta.get("checkpoint_epoch")
            elapsed_sec = cached_meta.get("elapsed_sec")
            sps = cached_meta.get("sentences_per_sec")

            if compute_ppl and ppl_val is None:
                src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
                model, cfg, ckpt_epoch = load_model_for_eval(
                    model_key, torch_device, checkpoints_dir=checkpoints_dir, model_cache=model_cache
                )
                batch_size = int(cfg.get("data", {}).get("batch_size", 64))
                max_len = int(cfg.get("decoding", {}).get("max_len", cfg.get("data", {}).get("max_len", DEFAULT_MAX_SEQ_LEN)))
                _, loader = build_split_dataloader(
                    data_dir, split, src_tok, tgt_tok, batch_size=batch_size, max_len=max_len,
                    pin_memory=(torch_device.type == "cuda"),
                )
                loss_val, ppl_val = compute_unsmoothed_ppl(model, loader, torch_device, pad_id=tgt_tok.pad_id)

            scores = score_predictions(preds, ref_lines)
            summary = {
                "model_key": model_key,
                "label": MODEL_REGISTRY[model_key].label,
                "split": split,
                "strategy": strategy,
                "beam_size": resolved_beam,
                "length_penalty": resolved_lp,
                "pred_path": str(txt_file),
                "cache_source": "cache_txt",
                "num_sentences": expected_n,
                "checkpoint_epoch": ckpt_epoch,
                "loss": loss_val,
                "ppl": ppl_val,
                "elapsed_sec": elapsed_sec,
                "sentences_per_sec": sps,
                **scores,
            }
            _write_json(meta_file, summary)
            print(
                f"[CACHE] {model_key} | {split}_{decode_tag(strategy, resolved_beam, resolved_lp)} "
                f"-> BLEU={summary['bleu']:.2f} chrF2++={summary['chrf2pp']:.2f} "
                f"PPL={summary['ppl'] if summary['ppl'] is not None else 'n/a'}",
                flush=True,
            )
            return {**summary, "predictions": preds, "references": ref_lines, "src_lines": src_lines}

    # Fresh decode path
    src_tok, tgt_tok = load_tokenizers_from_dir(data_dir)
    model, cfg, ckpt_epoch = load_model_for_eval(
        model_key, torch_device, checkpoints_dir=checkpoints_dir, model_cache=model_cache
    )
    batch_size = int(cfg.get("data", {}).get("batch_size", 64))
    max_len = int(cfg.get("decoding", {}).get("max_len", cfg.get("data", {}).get("max_len", DEFAULT_MAX_SEQ_LEN)))
    _, loader = build_split_dataloader(
        data_dir,
        split,
        src_tok,
        tgt_tok,
        batch_size=batch_size,
        max_len=max_len,
        pin_memory=(torch_device.type == "cuda"),
    )

    loss_val: float | None = None
    ppl_val: float | None = None
    if compute_ppl:
        loss_val, ppl_val = compute_unsmoothed_ppl(model, loader, torch_device, pad_id=tgt_tok.pad_id)

    tag = decode_tag(strategy, resolved_beam, resolved_lp)
    print(f"[RUN] Giai ma {model_key} | {split}_{tag} tren {torch_device}...", flush=True)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = translate_dataloader(
        model=model,
        dataloader=loader,
        tgt_tokenizer=tgt_tok,
        strategy=strategy,
        beam_size=resolved_beam,
        length_penalty=resolved_lp,
        max_len=max_len,
        device=torch_device,
    )
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = round(time.perf_counter() - t0, 2)
    sps = round(expected_n / max(elapsed_sec, 1e-6), 2)

    preds = [str(p) for p in res["predictions"]]
    txt_file.parent.mkdir(parents=True, exist_ok=True)
    txt_file.write_text("\n".join(preds) + "\n", encoding="utf-8")

    scores = score_predictions(preds, ref_lines)
    summary = {
        "model_key": model_key,
        "label": MODEL_REGISTRY[model_key].label,
        "split": split,
        "strategy": strategy,
        "beam_size": resolved_beam,
        "length_penalty": resolved_lp,
        "pred_path": str(txt_file),
        "cache_source": "fresh_decode",
        "num_sentences": expected_n,
        "checkpoint_epoch": ckpt_epoch,
        "loss": loss_val,
        "ppl": ppl_val,
        "elapsed_sec": elapsed_sec,
        "sentences_per_sec": sps,
        **scores,
    }
    _write_json(meta_file, summary)
    print(
        f"[DONE] {model_key} | {split}_{tag} -> BLEU={summary['bleu']:.2f} "
        f"chrF2++={summary['chrf2pp']:.2f} PPL={summary['ppl'] if summary['ppl'] is not None else 'n/a'} "
        f"({elapsed_sec:.2f}s, {sps:.2f} sent/s)",
        flush=True,
    )
    return {**summary, "predictions": preds, "references": ref_lines, "src_lines": src_lines}
