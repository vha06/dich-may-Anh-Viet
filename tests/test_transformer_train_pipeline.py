"""Integration tests for Transformer YAML config, train.py wiring, Noam LR, resume, and eval."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.evaluate import evaluate_checkpoint
from scripts.train import build_model_from_config, build_optimizer_from_config, load_config
from src.data.dataset import TranslationDataset, create_dataloader
from src.data.tokenizer import DEFAULT_VOCAB_SIZE, PAD_ID, load_tokenizer
from src.models.transformer import Transformer
from src.training import Trainer, build_loss_pair, build_scheduler


class TestTransformerTrainPipeline(unittest.TestCase):
    """Test suite verifying Transformer training & evaluation pipeline end-to-end."""

    def test_transformer_small_yaml_model_optimizer_and_noam_lr_schedule(self) -> None:
        cfg_path = Path("configs/transformer_small.yaml")
        self.assertTrue(cfg_path.exists(), "Thieu configs/transformer_small.yaml")
        cfg = load_config(cfg_path)

        model = build_model_from_config(cfg)
        self.assertIsInstance(model, Transformer)
        assert isinstance(model, Transformer)
        # Ensure building the model did NOT strip 'arch' from cfg['model']
        self.assertEqual(cfg["model"]["arch"], "transformer")
        self.assertEqual(model.parameter_breakdown()["total"], 11_476_800)
        self.assertFalse(model.norm_first)
        self.assertTrue(model.tie_output_projection)
        self.assertEqual(model.dropout_rate, 0.2)

        optimizer = build_optimizer_from_config(model, cfg["training"])
        self.assertEqual(optimizer.param_groups[0]["betas"], (0.9, 0.98))
        self.assertAlmostEqual(optimizer.param_groups[0]["eps"], 1e-9, places=15)

        # Also test explicit float() casting when YAML supplies numeric strings
        str_opt = build_optimizer_from_config(
            model,
            {"lr": "5e-4", "eps": "1e-9", "betas": ["0.9", "0.98"], "weight_decay": "0.0"},
        )
        self.assertEqual(str_opt.param_groups[0]["betas"], (0.9, 0.98))
        self.assertAlmostEqual(str_opt.param_groups[0]["eps"], 1e-9, places=15)

        sched_params = dict(cfg["training"]["scheduler_params"])
        scheduler = build_scheduler(
            optimizer,
            scheduler_type=str(cfg["training"]["scheduler_type"]),
            **sched_params,
        )
        # Step 1 (batch 1 before first scheduler.step()): 256^-0.5 * 4000^-1.5 ~= 2.470529e-7
        step1_lr = float(optimizer.param_groups[0]["lr"])
        expected_step1 = (256 ** (-0.5)) * (4000 ** (-1.5))
        self.assertAlmostEqual(step1_lr, expected_step1, places=11)
        self.assertNotAlmostEqual(step1_lr, 0.0005, places=6)

        # Step 4000 (warmup peak): 256^-0.5 * 4000^-0.5 ~= 9.882118e-4
        expected_step4000 = (256 ** (-0.5)) * (4000 ** (-0.5))
        self.assertAlmostEqual(scheduler._compute_lr(4000), expected_step4000, places=7)
        for _ in range(3999):
            scheduler.step()
        self.assertAlmostEqual(float(optimizer.param_groups[0]["lr"]), expected_step4000, places=7)

    def _build_small_transformer_trainer(
        self,
        tmp_dir: Path,
        save_best_by: str = "val_bleu",
        early_stopping_patience: int = 5,
        grad_accum_steps: int = 1,
    ) -> tuple[Trainer, Path, Path]:
        val_en = Path("data/processed/val.en")
        val_vi = Path("data/processed/val.vi")
        bpe_en = Path("data/tokenizer/bpe_en.json")
        bpe_vi = Path("data/tokenizer/bpe_vi.json")
        if not (val_en.exists() and val_vi.exists() and bpe_en.exists() and bpe_vi.exists()):
            self.skipTest("Thieu du lieu hoac model BPE de chay Transformer Trainer test.")

        torch.manual_seed(42)
        src_tok = load_tokenizer(bpe_en, tokenizer_type="bpe")
        tgt_tok = load_tokenizer(bpe_vi, tokenizer_type="bpe")
        ds = TranslationDataset(val_en, val_vi, src_tok, tgt_tok, max_len=32, pre_tokenize=True)
        train_loader = create_dataloader(ds, batch_size=8, shuffle=False)
        val_loader = create_dataloader(ds, batch_size=8, shuffle=False)

        cfg = {
            "experiment": {"name": "unit_test_transformer", "seed": 42},
            "data": {
                "processed_dir": "data/processed",
                "tokenizer_dir": "data/tokenizer",
                "tokenizer_type": "bpe",
                "max_len": 32,
                "batch_size": 8,
            },
            "model": {
                "arch": "transformer",
                "src_vocab_size": DEFAULT_VOCAB_SIZE,
                "tgt_vocab_size": DEFAULT_VOCAB_SIZE,
                "d_model": 64,
                "num_heads": 4,
                "num_layers": 2,
                "d_ff": 128,
                "dropout": 0.1,
                "max_len": 64,
                "activation": "relu",
                "norm_first": False,
                "bias": True,
                "tie_output_projection": True,
            },
            "training": {
                "lr": 0.0005,
                "betas": [0.9, 0.98],
                "eps": 1e-9,
                "weight_decay": 0.0,
                "test_beam_size": 2,
                "test_length_penalty": 0.6,
            },
        }
        model = build_model_from_config(cfg)
        optimizer = build_optimizer_from_config(model, cfg["training"])
        scheduler = build_scheduler(optimizer, "noam", d_model=64, warmup_steps=100, factor=1.0)
        train_loss_fn, eval_loss_fn = build_loss_pair(pad_id=PAD_ID, train_label_smoothing=0.1)

        ckpt_dir = tmp_dir / "checkpoints"
        out_dir = tmp_dir / "outputs"
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loss_fn=train_loss_fn,
            eval_loss_fn=eval_loss_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            tgt_tokenizer=tgt_tok,
            config=copy.deepcopy(cfg),
            device="cpu",
            checkpoint_dir=ckpt_dir,
            output_dir=out_dir,
            use_amp=True,
            grad_clip=1.0,
            grad_accum_steps=grad_accum_steps,
            teacher_forcing_ratio=1.0,
            save_best_by=save_best_by,
            early_stopping_patience=early_stopping_patience,
            eval_decode_strategy="greedy",
            max_decode_len=16,
            wandb_run=None,
            show_progress=False,
        )
        return trainer, ckpt_dir, out_dir

    def test_transformer_trainer_fit_resume_and_best_metric_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trainer1, ckpt_dir, _ = self._build_small_transformer_trainer(tmp_dir)
            # Confirm initial best_metric is -inf so even val_bleu == 0.0 saves best_model.pt
            self.assertEqual(trainer1.best_metric, float("-inf"))

            hist1 = trainer1.fit(num_epochs=2, max_train_batches=2, max_val_batches=1)
            self.assertEqual(len(hist1), 2)
            self.assertEqual(trainer1.global_step, 4)
            self.assertTrue((ckpt_dir / "best_model.pt").exists())
            self.assertTrue((ckpt_dir / "last_model.pt").exists())
            self.assertGreaterEqual(trainer1.best_epoch, 1)

            last_payload = torch.load(
                ckpt_dir / "last_model.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(last_payload["config"]["model"]["arch"], "transformer")

            trainer2, _, _ = self._build_small_transformer_trainer(tmp_dir)
            resumed_epoch = trainer2.load_checkpoint(ckpt_dir / "last_model.pt")
            self.assertEqual(resumed_epoch, 3)
            self.assertEqual(trainer2.global_step, 4)
            self.assertEqual(trainer2.best_metric, trainer1.best_metric)
            self.assertEqual(trainer2.scheduler.last_epoch, trainer1.scheduler.last_epoch)

            hist2 = trainer2.fit(num_epochs=3, max_train_batches=2, max_val_batches=1)
            self.assertEqual(len(hist2), 3)
            self.assertEqual(trainer2.global_step, 6)

    def test_transformer_evaluate_checkpoint_greedy_and_beam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trainer, ckpt_dir, out_dir = self._build_small_transformer_trainer(tmp_dir)
            trainer.fit(num_epochs=1, max_train_batches=1, max_val_batches=1)

            best_ckpt = ckpt_dir / "best_model.pt"
            eval_json = out_dir / "eval_val_beam.json"
            report_greedy = evaluate_checkpoint(
                checkpoint_path=best_ckpt,
                split="val",
                strategy="greedy",
                batch_size=8,
                device="cpu",
                max_batches=1,
            )
            report_beam = evaluate_checkpoint(
                checkpoint_path=best_ckpt,
                split="val",
                strategy="beam",
                beam_size=2,
                length_penalty=0.6,
                batch_size=8,
                device="cpu",
                output_path=eval_json,
                max_batches=1,
            )
            self.assertEqual(report_greedy["num_sentences"], 8)
            self.assertEqual(report_beam["num_sentences"], 8)
            self.assertEqual(report_beam["strategy"], "beam")
            self.assertTrue(eval_json.exists())

    def test_optimizer_validation_errors(self) -> None:
        model = torch.nn.Linear(4, 4)
        with self.assertRaises(ValueError):
            build_optimizer_from_config(model, {"betas": [0.9]})
        with self.assertRaises(ValueError):
            build_optimizer_from_config(model, {"betas": "0.9"})
        with self.assertRaises(ValueError):
            build_optimizer_from_config(model, {"optimizer_type": "sgd"})

    def test_optimizer_adamw_and_model_type_alias(self) -> None:
        cfg = {
            "model": {
                "type": "seq2seq_lstm",
                "src_vocab_size": 32,
                "tgt_vocab_size": 32,
                "embed_dim": 16,
                "enc_hidden_dim": 16,
                "dec_hidden_dim": 32,
                "num_layers": 1,
                "dropout": 0.0,
            }
        }
        model = build_model_from_config(cfg)
        self.assertEqual(cfg["model"]["type"], "seq2seq_lstm")
        opt = build_optimizer_from_config(
            model,
            {"optimizer_type": "adamw", "lr": "1e-3", "weight_decay": "1e-4"},
        )
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertAlmostEqual(opt.param_groups[0]["weight_decay"], 1e-4, places=10)

    def test_transformer_preln_yaml_and_grad_accum_4_scheduler_sync(self) -> None:
        cfg_path = Path("configs/transformer_small_preln.yaml")
        self.assertTrue(cfg_path.exists(), "Thieu configs/transformer_small_preln.yaml")
        cfg = load_config(cfg_path)

        model = build_model_from_config(cfg)
        self.assertIsInstance(model, Transformer)
        assert isinstance(model, Transformer)
        self.assertEqual(cfg["model"]["arch"], "transformer")
        self.assertTrue(model.norm_first)
        self.assertTrue(model.tie_output_projection)
        self.assertEqual(model.parameter_breakdown()["total"], 11_477_824)

        opt = build_optimizer_from_config(model, cfg["training"])
        self.assertIsInstance(opt, torch.optim.AdamW)
        self.assertEqual(opt.param_groups[0]["betas"], (0.9, 0.98))
        self.assertAlmostEqual(opt.param_groups[0]["eps"], 1e-9, places=15)
        self.assertAlmostEqual(opt.param_groups[0]["weight_decay"], 1e-4, places=10)
        self.assertEqual(cfg["training"]["grad_accum_steps"], 4)

        sched_params = dict(cfg["training"]["scheduler_params"])
        scheduler = build_scheduler(
            opt,
            scheduler_type=str(cfg["training"]["scheduler_type"]),
            **sched_params,
        )
        expected_step1000 = 0.4 * (256 ** (-0.5)) * (1000 ** (-0.5))
        self.assertAlmostEqual(scheduler._compute_lr(1000), expected_step1000, places=6)
        for _ in range(999):
            scheduler.step()
        self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), expected_step1000, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trainer, _, _ = self._build_small_transformer_trainer(tmp_dir, grad_accum_steps=4)

            opt_calls = 0
            sched_calls = 0
            orig_opt_step = trainer.optimizer.step
            orig_sched_step = trainer.scheduler.step

            def wrapped_opt_step(*args, **kwargs):
                nonlocal opt_calls
                opt_calls += 1
                return orig_opt_step(*args, **kwargs)

            def wrapped_sched_step(*args, **kwargs):
                nonlocal sched_calls
                sched_calls += 1
                return orig_sched_step(*args, **kwargs)

            trainer.optimizer.step = wrapped_opt_step  # type: ignore[method-assign]
            trainer.scheduler.step = wrapped_sched_step  # type: ignore[method-assign]

            # 6 micro-batches with grad_accum_steps=4 -> 1 full window (4) + 1 tail window (2) = 2 updates
            stats = trainer.train_one_epoch(epoch=1, max_batches=6)
            self.assertEqual(opt_calls, 2)
            self.assertEqual(sched_calls, 2)
            self.assertEqual(trainer.global_step, 2)
            self.assertGreater(stats["train_loss"], 5.0)

            with self.assertRaises(ValueError):
                self._build_small_transformer_trainer(tmp_dir, grad_accum_steps=0)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Kiem thu Transformer Train Pipeline & Evaluation Script ===")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTransformerTrainPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
