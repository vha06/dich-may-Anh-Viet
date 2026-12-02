"""Model-agnostic NMT Trainer supporting AMP, checkpoint resume, Early Stopping, and W&B."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, PAD_ID, BaseTokenizer
from src.evaluation.decode import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_LENGTH_PENALTY,
    DecodeResult,
    translate_dataloader,
)
from src.training.losses import TranslationLoss, compute_perplexity


def build_forward_adapter(
    model: nn.Module,
    pad_id: int = PAD_ID,
) -> Callable[[nn.Module, dict[str, torch.Tensor], float], torch.Tensor]:
    """Build a model-agnostic forward callable working across Hà/Hưng Seq2SeqLSTM and Transformers."""
    sig = inspect.signature(model.forward)
    params = set(sig.parameters.keys())
    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )
    is_transformer = callable(getattr(model, "encode", None)) and callable(
        getattr(model, "decode", None)
    )
    is_hung_seq2seq = (
        (not is_transformer)
        and ("tgt_input" in params)
        and ("tgt_input_ids" not in params)
    )

    def _adapter(
        mdl: nn.Module,
        batch: dict[str, torch.Tensor],
        teacher_forcing_ratio: float,
    ) -> torch.Tensor:
        call_kwargs: dict[str, Any] = {}
        if is_hung_seq2seq:
            if has_kwargs or "src_mask" in params:
                call_kwargs["src_mask"] = batch["src_ids"] == pad_id
            if has_kwargs or "teacher_forcing_ratio" in params:
                call_kwargs["teacher_forcing_ratio"] = teacher_forcing_ratio
            output = mdl(batch["src_ids"], batch["tgt_input_ids"], **call_kwargs)
        else:
            if has_kwargs or "src_lengths" in params:
                call_kwargs["src_lengths"] = batch["src_lengths"]
            if has_kwargs or "teacher_forcing_ratio" in params:
                call_kwargs["teacher_forcing_ratio"] = teacher_forcing_ratio
            output = mdl(
                batch["src_ids"], tgt_input_ids=batch["tgt_input_ids"], **call_kwargs
            )
        return output[0] if isinstance(output, tuple) else output

    return _adapter


def _resolve_amp_setup(
    use_amp: bool,
    amp_dtype: str,
    device: torch.device,
) -> tuple[bool, torch.dtype | None, bool]:
    """Select safe AMP configuration (bfloat16 preferred on Ada/RTX 4060, float16 fallback)."""
    if not use_amp or device.type != "cuda":
        return False, None, False

    kind = amp_dtype.strip().lower()
    if kind == "auto":
        resolved = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif kind in ("bf16", "bfloat16"):
        resolved = torch.bfloat16
    elif kind in ("fp16", "float16"):
        resolved = torch.float16
    else:
        raise ValueError(
            f"Khong ho tro amp_dtype={amp_dtype!r}; chon 'auto', 'bfloat16', hoac 'float16'."
        )

    use_scaler = resolved == torch.float16
    return True, resolved, use_scaler


class Trainer:
    """Unified training, validation, checkpointing, and W&B orchestrator for NMT models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: Any,
        train_loss_fn: TranslationLoss,
        eval_loss_fn: TranslationLoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tgt_tokenizer: BaseTokenizer,
        config: dict[str, Any],
        device: torch.device | str = "cpu",
        checkpoint_dir: str | Path = Path("checkpoints/baseline_lstm"),
        output_dir: str | Path = Path("outputs/baseline_lstm"),
        forward_fn: Callable[[nn.Module, dict[str, torch.Tensor], float], torch.Tensor]
        | None = None,
        decode_fn: Callable[..., DecodeResult] | None = None,
        use_amp: bool = True,
        amp_dtype: str = "auto",
        grad_clip: float = 1.0,
        teacher_forcing_ratio: float = 1.0,
        save_best_by: str = "val_bleu",
        early_stopping_patience: int = 5,
        eval_decode_strategy: str = "greedy",
        eval_beam_size: int = DEFAULT_BEAM_SIZE,
        eval_length_penalty: float = DEFAULT_LENGTH_PENALTY,
        max_decode_len: int = DEFAULT_MAX_SEQ_LEN,
        wandb_run: Any = None,
        show_progress: bool = True,
        grad_accum_steps: int = 1,
        min_teacher_forcing_ratio: float | None = None,
        pad_id: int | None = None,
    ) -> None:
        if save_best_by not in ("val_bleu", "val_loss"):
            raise ValueError(
                f"save_best_by phai la 'val_bleu' hoac 'val_loss', nhan {save_best_by!r}"
            )
        if early_stopping_patience < 0:
            raise ValueError("early_stopping_patience phai >= 0")
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps phai >= 1, nhan {grad_accum_steps}")
        if min_teacher_forcing_ratio is not None and not (
            0.0 <= float(min_teacher_forcing_ratio) <= float(teacher_forcing_ratio)
        ):
            raise ValueError(
                f"min_teacher_forcing_ratio ({min_teacher_forcing_ratio}) phai nam trong [0.0, {teacher_forcing_ratio}]"
            )

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loss_fn = train_loss_fn
        self.eval_loss_fn = eval_loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tgt_tokenizer = tgt_tokenizer
        self.config = config

        self.checkpoint_dir = Path(checkpoint_dir)
        self.output_dir = Path(output_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.pad_id = (
            int(getattr(train_loss_fn, "pad_id", PAD_ID))
            if pad_id is None
            else int(pad_id)
        )
        self.forward_fn = (
            forward_fn
            if forward_fn is not None
            else build_forward_adapter(self.model, pad_id=self.pad_id)
        )
        self.decode_fn = decode_fn
        self.grad_clip = float(grad_clip)
        self.grad_accum_steps = int(grad_accum_steps)
        self.teacher_forcing_ratio = float(teacher_forcing_ratio)
        self.min_teacher_forcing_ratio = (
            None
            if min_teacher_forcing_ratio is None
            else float(min_teacher_forcing_ratio)
        )
        self.save_best_by = save_best_by
        self.early_stopping_patience = int(early_stopping_patience)
        self.eval_decode_strategy = eval_decode_strategy
        self.eval_beam_size = int(eval_beam_size)
        self.eval_length_penalty = float(eval_length_penalty)
        self.max_decode_len = int(max_decode_len)
        self.wandb_run = wandb_run
        self.show_progress = show_progress

        self.amp_enabled, self.amp_torch_dtype, use_scaler = _resolve_amp_setup(
            use_amp=use_amp, amp_dtype=amp_dtype, device=self.device
        )
        self.scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda") if use_scaler else None
        )

        self.best_metric: float = (
            float("-inf") if self.save_best_by == "val_bleu" else float("inf")
        )
        self.best_epoch: int = 0
        self.early_stopping_counter: int = 0
        self.global_step: int = 0
        self.start_epoch: int = 1
        self.history: list[dict[str, Any]] = []

    def _move_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _current_lr(self) -> float:
        if self.scheduler is not None and hasattr(self.scheduler, "get_last_lr"):
            return float(self.scheduler.get_last_lr()[0])
        return float(self.optimizer.param_groups[0]["lr"])

    def _resolve_teacher_forcing_ratio(self, epoch: int, num_epochs: int) -> float:
        if (
            self.min_teacher_forcing_ratio is None
            or self.min_teacher_forcing_ratio == self.teacher_forcing_ratio
        ):
            return self.teacher_forcing_ratio
        progress = (epoch - 1) / max(1, num_epochs - 1)
        return round(
            self.teacher_forcing_ratio
            - progress * (self.teacher_forcing_ratio - self.min_teacher_forcing_ratio),
            4,
        )

    def train_one_epoch(
        self,
        epoch: int,
        max_batches: int | None = None,
        teacher_forcing_ratio: float | None = None,
    ) -> dict[str, float]:
        """Run one training epoch with token-weighted loss, grad accumulation, clipping, and batch LR step."""
        self.model.train()
        start_time = time.perf_counter()

        cur_tf = (
            self.teacher_forcing_ratio
            if teacher_forcing_ratio is None
            else float(teacher_forcing_ratio)
        )
        total_loss_sum = 0.0
        total_tokens = 0
        grad_norm_sum = 0.0
        num_steps = 0

        total_iter = (
            min(len(self.train_loader), max_batches)
            if max_batches is not None
            else len(self.train_loader)
        )
        accum = self.grad_accum_steps
        iterator = tqdm(
            self.train_loader,
            total=total_iter,
            desc=f"Epoch {epoch} [Train]",
            leave=False,
            disable=not self.show_progress,
        )

        self.optimizer.zero_grad(set_to_none=True)
        for batch_idx, raw_batch in enumerate(iterator):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = self._move_batch(raw_batch)
            step_idx = batch_idx + 1
            window_start = (batch_idx // accum) * accum
            window_size = min(accum, total_iter - window_start)

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_torch_dtype,
                enabled=self.amp_enabled,
            ):
                logits = self.forward_fn(self.model, batch, cur_tf)
                loss, batch_tokens = self.train_loss_fn(logits, batch["tgt_output_ids"])

            loss_val = float(loss.item())
            total_loss_sum += loss_val * batch_tokens
            total_tokens += batch_tokens
            scaled_loss = loss / window_size

            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % accum == 0 or step_idx == total_iter:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    if self.grad_clip > 0.0:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip
                            )
                        )
                    else:
                        grad_norm = 0.0
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    step_executed = self.scaler.get_scale() >= scale_before
                else:
                    if self.grad_clip > 0.0:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.grad_clip
                            )
                        )
                    else:
                        grad_norm = 0.0
                    self.optimizer.step()
                    step_executed = True

                self.optimizer.zero_grad(set_to_none=True)

                if (
                    self.scheduler is not None
                    and self.scheduler.step_mode == "batch"
                    and step_executed
                ):
                    self.scheduler.step()

                grad_norm_sum += grad_norm
                num_steps += 1
                self.global_step += 1

            if self.show_progress:
                iterator.set_postfix(
                    loss=f"{loss_val:.4f}",
                    lr=f"{self._current_lr():.2e}",
                )

        if total_tokens == 0:
            raise RuntimeError("Khong co batch nao duoc xu ly trong train_one_epoch.")

        avg_loss = total_loss_sum / total_tokens
        return {
            "train_loss": round(avg_loss, 4),
            "train_ppl": round(compute_perplexity(avg_loss), 4),
            "grad_norm": round(grad_norm_sum / max(num_steps, 1), 4),
            "lr": self._current_lr(),
            "teacher_forcing_ratio": cur_tf,
            "train_tokens": total_tokens,
            "train_time_sec": round(time.perf_counter() - start_time, 2),
        }

    def validate(self, max_batches: int | None = None) -> dict[str, Any]:
        """Compute unsmoothed val_loss, val_ppl, optional smoothed loss, and SacreBLEU."""
        was_training = self.model.training
        self.model.eval()
        start_time = time.perf_counter()

        total_loss_sum = 0.0
        total_smoothed_loss_sum = 0.0
        track_smoothed = self.train_loss_fn.label_smoothing > 0.0
        total_tokens = 0
        try:
            with torch.no_grad():
                for batch_idx, raw_batch in enumerate(self.val_loader):
                    if max_batches is not None and batch_idx >= max_batches:
                        break
                    batch = self._move_batch(raw_batch)
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_torch_dtype,
                        enabled=self.amp_enabled,
                    ):
                        logits = self.forward_fn(self.model, batch, 1.0)
                        loss, batch_tokens = self.eval_loss_fn(
                            logits, batch["tgt_output_ids"]
                        )
                        if track_smoothed:
                            smoothed_loss, _ = self.train_loss_fn(
                                logits, batch["tgt_output_ids"]
                            )
                            total_smoothed_loss_sum += float(smoothed_loss.item()) * batch_tokens
                    total_loss_sum += float(loss.item()) * batch_tokens
                    total_tokens += batch_tokens

            val_loss = total_loss_sum / max(total_tokens, 1)
            val_ppl = compute_perplexity(val_loss)
            if track_smoothed:
                val_loss_smoothed_raw = total_smoothed_loss_sum / max(total_tokens, 1)
                val_loss_smoothed: float | None = round(val_loss_smoothed_raw, 4)
                val_ppl_smoothed: float | None = round(
                    compute_perplexity(val_loss_smoothed_raw), 4
                )
            else:
                val_loss_smoothed = None
                val_ppl_smoothed = None

            decode_res = translate_dataloader(
                self.model,
                self.val_loader,
                self.tgt_tokenizer,
                strategy=self.eval_decode_strategy,
                beam_size=self.eval_beam_size,
                length_penalty=self.eval_length_penalty,
                max_len=self.max_decode_len,
                device=self.device,
                decode_fn=self.decode_fn,
                max_batches=max_batches,
            )

            sample_pairs = [
                {
                    "prediction": decode_res["predictions"][i],
                    "reference": decode_res["references"][i],
                }
                for i in range(min(3, decode_res["num_sentences"]))
            ]

            return {
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 4),
                "val_loss_smoothed": val_loss_smoothed,
                "val_ppl_smoothed": val_ppl_smoothed,
                "val_bleu": decode_res["bleu"],
                "val_precisions": decode_res["metrics"]["precisions"],
                "val_bp": decode_res["metrics"]["brevity_penalty"],
                "bleu_signature": decode_res["metrics"]["signature"],
                "val_num_sentences": decode_res["num_sentences"],
                "sample_pairs": sample_pairs,
                "val_time_sec": round(time.perf_counter() - start_time, 2),
            }
        finally:
            self.model.train(was_training)

    def _is_better_metric(self, current: float) -> bool:
        if self.save_best_by == "val_bleu":
            return current > self.best_metric
        return current < self.best_metric

    def save_checkpoint(self, path: str | Path, epoch: int) -> None:
        """Persist full training state (including best_metric & early_stopping_counter)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "scaler_state_dict": (
                self.scaler.state_dict() if self.scaler is not None else None
            ),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "early_stopping_counter": self.early_stopping_counter,
            "save_best_by": self.save_best_by,
            "history": self.history,
            "config": self.config,
        }
        torch.save(payload, out_path)

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore complete training state cleanly for seamless --resume."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Khong tim thay checkpoint: {in_path}")

        payload = torch.load(in_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if self.scheduler is not None and payload.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        if self.scaler is not None and payload.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(payload["scaler_state_dict"])

        self.global_step = int(payload.get("global_step", 0))
        self.best_metric = float(
            payload.get(
                "best_metric",
                float("-inf") if self.save_best_by == "val_bleu" else float("inf"),
            )
        )
        self.best_epoch = int(payload.get("best_epoch", 0))
        self.early_stopping_counter = int(payload.get("early_stopping_counter", 0))
        self.history = list(payload.get("history", []))
        self.start_epoch = int(payload["epoch"]) + 1
        return self.start_epoch

    def _log_to_wandb(self, record: dict[str, Any], sample_pairs: Sequence[dict[str, str]]) -> None:
        if self.wandb_run is None:
            return
        log_payload: dict[str, Any] = {
            "epoch": record["epoch"],
            "global_step": record["global_step"],
            "train/loss": record["train_loss"],
            "train/ppl": record["train_ppl"],
            "train/grad_norm": record["grad_norm"],
            "train/lr": record["lr"],
            "train/time_sec": record["train_time_sec"],
            "val/loss": record["val_loss"],
            "val/ppl": record["val_ppl"],
            "val/bleu": record["val_bleu"],
            "val/bp": record["val_bp"],
            "val/time_sec": record["val_time_sec"],
            "best_metric": self.best_metric,
            "early_stopping_counter": self.early_stopping_counter,
            "system/gpu_mem_mb": record["gpu_mem_mb"],
        }
        if record.get("val_loss_smoothed") is not None:
            log_payload["val/loss_smoothed"] = record["val_loss_smoothed"]
            log_payload["val/ppl_smoothed"] = record["val_ppl_smoothed"]
        try:
            import wandb

            if sample_pairs:
                table = wandb.Table(columns=["epoch", "prediction", "reference"])
                for pair in sample_pairs:
                    table.add_data(record["epoch"], pair["prediction"], pair["reference"])
                log_payload["val/samples"] = table
        except Exception:
            pass
        self.wandb_run.log(log_payload, step=record["global_step"])

    def fit(
        self,
        num_epochs: int,
        max_train_batches: int | None = None,
        max_val_batches: int | None = None,
    ) -> list[dict[str, Any]]:
        """Execute multi-epoch training loop with validation, checkpointing, and Early Stopping."""
        if self.start_epoch > num_epochs:
            return self.history

        best_path = self.checkpoint_dir / "best_model.pt"
        last_path = self.checkpoint_dir / "last_model.pt"
        history_path = self.output_dir / "history.json"

        for epoch in range(self.start_epoch, num_epochs + 1):
            cur_tf = self._resolve_teacher_forcing_ratio(epoch, num_epochs)
            train_stats = self.train_one_epoch(
                epoch,
                max_batches=max_train_batches,
                teacher_forcing_ratio=cur_tf,
            )
            val_stats = self.validate(max_batches=max_val_batches)

            epoch_lr = float(train_stats["lr"])
            if self.scheduler is not None and self.scheduler.step_mode == "epoch":
                if self.scheduler.requires_metric:
                    sched_mode = getattr(self.scheduler, "mode", "min")
                    metric_val = (
                        val_stats["val_bleu"]
                        if sched_mode == "max"
                        else val_stats["val_loss"]
                    )
                    self.scheduler.step(metric_val)
                else:
                    self.scheduler.step()

            current_metric = float(val_stats[self.save_best_by])
            improved = self._is_better_metric(current_metric)
            if improved:
                self.best_metric = current_metric
                self.best_epoch = epoch
                self.early_stopping_counter = 0
                self.save_checkpoint(best_path, epoch)
            else:
                self.early_stopping_counter += 1

            gpu_mem_mb = (
                round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 1)
                if self.device.type == "cuda"
                else 0.0
            )

            record: dict[str, Any] = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": train_stats["train_loss"],
                "train_ppl": train_stats["train_ppl"],
                "grad_norm": train_stats["grad_norm"],
                "lr": epoch_lr,
                "teacher_forcing_ratio": cur_tf,
                "train_time_sec": train_stats["train_time_sec"],
                "val_loss": val_stats["val_loss"],
                "val_ppl": val_stats["val_ppl"],
                "val_loss_smoothed": val_stats["val_loss_smoothed"],
                "val_ppl_smoothed": val_stats["val_ppl_smoothed"],
                "val_bleu": val_stats["val_bleu"],
                "val_precisions": val_stats["val_precisions"],
                "val_bp": val_stats["val_bp"],
                "val_time_sec": val_stats["val_time_sec"],
                "gpu_mem_mb": gpu_mem_mb,
                "is_best": improved,
                "best_metric": self.best_metric,
                "best_epoch": self.best_epoch,
                "early_stopping_counter": self.early_stopping_counter,
            }
            self.history.append(record)
            self.save_checkpoint(last_path, epoch)
            history_path.write_text(
                json.dumps(self.history, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._log_to_wandb(record, val_stats["sample_pairs"])

            tag = "* BEST *" if improved else f"patience {self.early_stopping_counter}/{self.early_stopping_patience}"
            print(
                f"[Epoch {epoch:02d}/{num_epochs:02d}] "
                f"train_loss={record['train_loss']:.4f} (ppl={record['train_ppl']:.2f}) | "
                f"val_loss={record['val_loss']:.4f} (ppl={record['val_ppl']:.2f}) | "
                f"val_bleu={record['val_bleu']:.2f} | lr={record['lr']:.2e} | "
                f"{record['train_time_sec'] + record['val_time_sec']:.1f}s | {tag}"
            )

            if (
                self.early_stopping_patience > 0
                and self.early_stopping_counter >= self.early_stopping_patience
            ):
                print(
                    f"Early Stopping kich hoat tai Epoch {epoch} "
                    f"(khong cai thien {self.save_best_by} trong {self.early_stopping_patience} epoch lien tiep)."
                )
                break

        self.start_epoch = (self.history[-1]["epoch"] + 1) if self.history else 1
        return self.history
