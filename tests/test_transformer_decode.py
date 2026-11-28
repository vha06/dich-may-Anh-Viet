"""Unit and integration tests for Transformer Greedy Search, Beam Search, and dispatch."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.dataset import TranslationDataset, create_dataloader
from src.data.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, load_tokenizer
from src.evaluation import (
    DecodeResult,
    beam_search_transformer,
    greedy_decode_transformer,
    translate_dataloader,
)
from src.models.transformer import build_transformer
from src.training import Trainer, build_loss_pair
from src.training.schedulers import NoamScheduler


class _StubTransformer(nn.Module):
    """Minimal duck-typed Transformer stub with deterministic prefix transitions."""

    def __init__(
        self,
        transitions: dict[tuple[int, tuple[int, ...]], tuple[dict[int, float], list[float]]],
        vocab_size: int = 12,
        d_model: int = 8,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.transitions = transitions
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.decode_calls: list[tuple[int, int]] = []

    def encode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, s_len = src_ids.shape
        device = src_ids.device
        enc_out = src_ids.unsqueeze(-1).float().expand(bsz, s_len, self.d_model)
        if src_mask is None:
            src_mask = (src_ids != self.pad_id).unsqueeze(1).unsqueeze(2)
        return enc_out, src_mask

    def decode(
        self,
        tgt_input_ids: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = tgt_mask
        _ = src_mask
        bsz, t_len = tgt_input_ids.shape
        s_len = enc_output.size(1)
        self.decode_calls.append((bsz, t_len))
        device = tgt_input_ids.device

        logits = torch.full((bsz, t_len, self.vocab_size), -50.0, device=device)
        cross_attn = torch.full((bsz, 2, t_len, s_len), 1.0 / s_len, device=device)

        for b in range(bsz):
            sent_id = int(round(float(enc_output[b, 0, 0].item())))
            prefix = tuple(int(x) for x in tgt_input_ids[b].tolist())
            rule = self.transitions.get((sent_id, prefix))
            if rule is not None:
                probs_map, attn_row = rule
                for tok_id, prob in probs_map.items():
                    logits[b, -1, tok_id] = math.log(prob)
                attn_tensor = torch.tensor(attn_row[:s_len], dtype=torch.float32, device=device)
                cross_attn[b, :, -1, :] = attn_tensor.unsqueeze(0).expand(2, -1)
            else:
                logits[b, -1, self.eos_id] = 0.0

        return logits, cross_attn


class TestTransformerDecoding(unittest.TestCase):
    """Test suite verifying Transformer greedy/beam decoding, constraints, and dispatch."""

    def test_invalid_pad_bos_masked_mode_restored_and_validation_errors(self) -> None:
        torch.manual_seed(42)
        model = build_transformer(
            src_vocab_size=64,
            tgt_vocab_size=64,
            d_model=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            dropout=0.2,
            max_len=16,
        )
        with torch.no_grad():
            assert model.output_projection.bias is not None
            model.output_projection.bias[PAD_ID] = 100.0
            model.output_projection.bias[BOS_ID] = 100.0

        src_ids = torch.tensor([[5, 6, 7, 8], [9, 10, PAD_ID, PAD_ID]], dtype=torch.long)
        src_lengths = torch.tensor([4, 2], dtype=torch.long)

        model.train()
        res_greedy = greedy_decode_transformer(model, src_ids, src_lengths, max_len=6)
        self.assertTrue(model.training, "greedy_decode_transformer phai khoi phuc train().")

        res_beam = beam_search_transformer(
            model, src_ids, src_lengths, beam_size=3, length_penalty=0.6, max_len=6
        )
        self.assertTrue(model.training, "beam_search_transformer phai khoi phuc train().")

        for seq in res_greedy.token_ids + res_beam.token_ids:
            self.assertNotIn(PAD_ID, seq)
            self.assertNotIn(BOS_ID, seq)

        with self.assertRaises(ValueError):
            greedy_decode_transformer(model, src_ids, max_len=0)
        with self.assertRaises(ValueError):
            greedy_decode_transformer(model, src_ids, max_len=17)  # > model.max_len=16
        with self.assertRaises(ValueError):
            greedy_decode_transformer(model, src_ids, length_penalty=-0.1)
        with self.assertRaises(ValueError):
            beam_search_transformer(model, src_ids, beam_size=0)
        with self.assertRaises(ValueError):
            beam_search_transformer(model, src_ids, length_penalty=-0.2)
        with self.assertRaises(ValueError):
            beam_search_transformer(model, src_ids, max_len=17)

    def test_beam_size_1_exact_equivalence_with_greedy_and_finished_score_freeze(self) -> None:
        torch.manual_seed(42)
        src_ids = torch.tensor([[4, 5, 6, 7, 0], [8, 9, 10, 0, 0]], dtype=torch.long)
        src_lengths = torch.tensor([4, 3], dtype=torch.long)

        for norm_first in (False, True):
            model = build_transformer(
                src_vocab_size=64,
                tgt_vocab_size=64,
                d_model=64,
                num_heads=4,
                num_layers=2,
                d_ff=128,
                dropout=0.2,
                norm_first=norm_first,
            ).cpu()
            res_greedy = greedy_decode_transformer(
                model, src_ids, src_lengths, max_len=8, length_penalty=0.0
            )
            res_beam = beam_search_transformer(
                model, src_ids, src_lengths, beam_size=1, length_penalty=0.0, max_len=8
            )
            self.assertEqual(res_greedy.token_ids, res_beam.token_ids)
            for g_score, b_score in zip(res_greedy.scores, res_beam.scores):
                self.assertAlmostEqual(g_score, b_score, places=5)
            assert res_greedy.attn_weights is not None and res_beam.attn_weights is not None
            for g_attn, b_attn in zip(res_greedy.attn_weights, res_beam.attn_weights):
                self.assertTrue(torch.allclose(g_attn, b_attn, atol=1e-5))

        # Sentence 0 stops at step 0 (EOS) while sentence 1 continues for 4 steps:
        # sentence 0 score MUST NOT accumulate log_probs on waiting steps.
        transitions = {
            (5, (BOS_ID,)): ({EOS_ID: 0.8, 4: 0.2}, [0.7, 0.3, 0.0]),
            (9, (BOS_ID,)): ({4: 0.9}, [0.4, 0.6, 0.0]),
            (9, (BOS_ID, 4)): ({5: 0.9}, [0.2, 0.8, 0.0]),
            (9, (BOS_ID, 4, 5)): ({6: 0.9}, [0.5, 0.5, 0.0]),
            (9, (BOS_ID, 4, 5, 6)): ({EOS_ID: 0.9}, [0.9, 0.1, 0.0]),
        }
        stub = _StubTransformer(transitions=transitions, vocab_size=12)
        src_stub = torch.tensor([[5, 11, PAD_ID], [9, 11, PAD_ID]], dtype=torch.long)
        res_stub = greedy_decode_transformer(stub, src_stub, max_len=6, length_penalty=0.0)

        self.assertEqual(res_stub.token_ids[0], [EOS_ID])
        self.assertEqual(res_stub.token_ids[1], [4, 5, 6, EOS_ID])
        expected_s0_logp = math.log(0.8 / (0.8 + 0.2))
        self.assertAlmostEqual(res_stub.scores[0], expected_s0_logp, places=5)

    def test_trap_graph_beam_beats_greedy_and_length_penalty_and_step0_active1(self) -> None:
        # Trap graph on sentence id 7:
        # Greedy path: BOS -> 4 (0.60) -> 5 (0.20) -> EOS => score = log(0.60) + log(0.20)
        # Optimal path: BOS -> 6 (0.40) -> 7 (0.95) -> EOS => score = log(0.40) + log(0.95)
        trap_transitions = {
            (7, (BOS_ID,)): ({4: 0.60, 6: 0.40}, [0.5, 0.5, 0.0, 0.0]),
            (7, (BOS_ID, 4)): ({5: 0.20, 8: 0.19, 9: 0.19, 10: 0.19, 11: 0.19, EOS_ID: 0.04}, [0.9, 0.1, 0.0, 0.0]),
            (7, (BOS_ID, 6)): ({7: 0.95, 9: 0.05}, [0.1, 0.9, 0.0, 0.0]),
            (7, (BOS_ID, 4, 5)): ({EOS_ID: 0.99, 8: 0.01}, [0.8, 0.2, 0.0, 0.0]),
            (7, (BOS_ID, 6, 7)): ({EOS_ID: 0.99, 9: 0.01}, [0.2, 0.8, 0.0, 0.0]),
        }
        stub = _StubTransformer(transitions=trap_transitions, vocab_size=12)
        src_ids = torch.tensor([[7, 10, 11, PAD_ID]], dtype=torch.long)
        src_lengths = torch.tensor([3], dtype=torch.long)

        res_greedy = greedy_decode_transformer(stub, src_ids, src_lengths, max_len=5)
        self.assertEqual(res_greedy.token_ids[0], [4, 5, EOS_ID])

        stub.decode_calls.clear()
        res_beam = beam_search_transformer(
            stub, src_ids, src_lengths, beam_size=2, length_penalty=0.0, max_len=5
        )
        # Step 0 must start with num_active == 1 ([[bos_id]])
        self.assertEqual(stub.decode_calls[0], (1, 1))
        self.assertEqual(res_beam.token_ids[0], [6, 7, EOS_ID])
        self.assertGreater(res_beam.scores[0], res_greedy.scores[0])
        assert res_beam.attn_weights is not None
        # Attention history must follow winning branch [BOS->6], [BOS,6->7], [BOS,6,7->EOS]
        self.assertTrue(
            torch.allclose(
                res_beam.attn_weights[0],
                torch.tensor([[0.5, 0.5, 0.0], [0.1, 0.9, 0.0], [0.2, 0.8, 0.0]]),
                atol=1e-5,
            )
        )

        # Length penalty flips preference toward longer sentence:
        # Short: BOS -> 4 (0.55) -> EOS (0.70) -> score = log(0.385) = -0.955 (len=2)
        # Long:  BOS -> 5 (0.45) -> 6 (0.95) -> 7 (0.95) -> 8 (0.95) -> EOS (0.95) -> score = -1.003 (len=5)
        lp_transitions = {
            (7, (BOS_ID,)): ({4: 0.55, 5: 0.45}, [0.5, 0.5]),
            (7, (BOS_ID, 4)): ({EOS_ID: 0.70, 9: 0.30}, [1.0, 0.0]),
            (7, (BOS_ID, 5)): ({6: 0.95, 9: 0.05}, [0.0, 1.0]),
            (7, (BOS_ID, 5, 6)): ({7: 0.95, 9: 0.05}, [0.5, 0.5]),
            (7, (BOS_ID, 5, 6, 7)): ({8: 0.95, 9: 0.05}, [0.5, 0.5]),
            (7, (BOS_ID, 5, 6, 7, 8)): ({EOS_ID: 0.95, 9: 0.05}, [0.5, 0.5]),
        }
        lp_stub = _StubTransformer(transitions=lp_transitions, vocab_size=12)
        src_lp = torch.tensor([[7, 10]], dtype=torch.long)

        res_alpha0 = beam_search_transformer(lp_stub, src_lp, beam_size=2, length_penalty=0.0, max_len=6)
        res_alpha12 = beam_search_transformer(lp_stub, src_lp, beam_size=2, length_penalty=1.2, max_len=6)
        self.assertEqual(res_alpha0.token_ids[0], [4, EOS_ID])
        self.assertEqual(res_alpha12.token_ids[0], [5, 6, 7, 8, EOS_ID])

    def test_exact_max_len_boundary_fallback_and_attn_contract(self) -> None:
        torch.manual_seed(42)
        model = build_transformer(
            src_vocab_size=32,
            tgt_vocab_size=32,
            d_model=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            dropout=0.1,
            max_len=8,
        )
        # Suppress EOS completely so fallback at max_len == model.max_len is triggered
        with torch.no_grad():
            assert model.output_projection.bias is not None
            model.output_projection.bias[EOS_ID] = -1e4

        src_ids = torch.tensor([[5, 6, 7, 8, 9, 0], [10, 11, 12, 0, 0, 0]], dtype=torch.long)

        observed_lengths: list[int] = []
        orig_decode = model.decode

        def spy_decode(tgt_input_ids: torch.Tensor, *args: Any, **kwargs: Any):
            observed_lengths.append(int(tgt_input_ids.size(1)))
            return orig_decode(tgt_input_ids, *args, **kwargs)

        model.decode = spy_decode  # type: ignore[method-assign]

        # Calling with max_len == model.max_len and src_lengths=None must never emit T = max_len + 1
        res_greedy = greedy_decode_transformer(model, src_ids, src_lengths=None, max_len=8)
        res_beam = beam_search_transformer(
            model, src_ids, src_lengths=None, beam_size=3, length_penalty=0.6, max_len=8
        )
        self.assertEqual(max(observed_lengths), 8)
        self.assertTrue(all(length <= 8 for length in observed_lengths))

        expected_s_lens = [5, 3]
        for res in (res_greedy, res_beam):
            self.assertIsNotNone(res.attn_weights)
            assert res.attn_weights is not None
            for seq, attn, s_len in zip(res.token_ids, res.attn_weights, expected_s_lens):
                self.assertEqual(len(seq), 8)
                self.assertEqual(tuple(attn.shape), (8, s_len))
                self.assertEqual(attn.device.type, "cpu")
                self.assertTrue(torch.allclose(attn.sum(dim=-1), torch.ones(8), atol=1e-5))

    def test_translate_dataloader_auto_dispatch_cpu_and_cuda(self) -> None:
        torch.manual_seed(42)

        class _WordTok:
            pad_id = PAD_ID
            eos_id = EOS_ID

            def __init__(self) -> None:
                self.vocab_size = 32

            def encode(self, text: str, add_special_tokens: bool = True, max_len: int | None = None) -> list[int]:
                ids = [4 + (sum(ord(c) for c in tok) % 24) for tok in text.split()]
                if add_special_tokens:
                    ids = [BOS_ID] + ids + [EOS_ID]
                return ids[:max_len] if max_len else ids

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                skip = {PAD_ID, BOS_ID, EOS_ID} if skip_special_tokens else set()
                return " ".join(f"w{i}" for i in ids if i not in skip)

        tok: Any = _WordTok()
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            (p / "val.en").write_text("hello world\ngood morning\n", encoding="utf-8")
            (p / "val.vi").write_text("xin chao\nchao buoi sang\n", encoding="utf-8")
            ds = TranslationDataset(p / "val.en", p / "val.vi", tok, tok, max_len=16)
            loader = create_dataloader(ds, batch_size=2, shuffle=False)

            model = build_transformer(
                src_vocab_size=32, tgt_vocab_size=32, d_model=32, num_heads=4, num_layers=2, d_ff=64
            )
            for strategy in ("greedy", "beam"):
                out = translate_dataloader(
                    model, loader, tok, strategy=strategy, beam_size=2, max_len=8, device="cpu"
                )
                self.assertEqual(out["strategy"], strategy)
                self.assertEqual(out["num_sentences"], 2)
                self.assertIsInstance(out["bleu"], float)

            if torch.cuda.is_available():
                model_cuda = model.cuda()
                out_cuda = translate_dataloader(
                    model_cuda, loader, tok, strategy="beam", beam_size=2, max_len=8, device="cuda"
                )
                self.assertEqual(out_cuda["num_sentences"], 2)
                self.assertIsInstance(out_cuda["bleu"], float)

    def test_real_val_batch_and_trainer_validate_integration_optional(self) -> None:
        val_en = Path("data/processed/val.en")
        val_vi = Path("data/processed/val.vi")
        bpe_en = Path("data/tokenizer/bpe_en.json")
        bpe_vi = Path("data/tokenizer/bpe_vi.json")
        if not (val_en.exists() and val_vi.exists() and bpe_en.exists() and bpe_vi.exists()):
            self.skipTest("Thieu du lieu val hoac BPE tokenizer de chay test batch that.")

        torch.manual_seed(42)
        src_tok = load_tokenizer(bpe_en, tokenizer_type="bpe")
        tgt_tok = load_tokenizer(bpe_vi, tokenizer_type="bpe")
        ds = TranslationDataset(val_en, val_vi, src_tok, tgt_tok, max_len=128, pre_tokenize=True)
        loader = create_dataloader(ds, batch_size=4, shuffle=False)

        model = build_transformer(
            src_vocab_size=src_tok.vocab_size,
            tgt_vocab_size=tgt_tok.vocab_size,
            d_model=256,
            num_heads=4,
            num_layers=2,
            d_ff=512,
        )
        res_beam = translate_dataloader(
            model,
            loader,
            tgt_tok,
            strategy="beam",
            beam_size=2,
            max_len=12,
            max_batches=1,
            device="cpu",
        )
        self.assertEqual(res_beam["num_sentences"], 4)
        self.assertIsInstance(res_beam["bleu"], float)

        with tempfile.TemporaryDirectory() as tmp_dir:
            train_loss_fn, eval_loss_fn = build_loss_pair(pad_id=PAD_ID, train_label_smoothing=0.1)
            optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
            scheduler = NoamScheduler(optimizer, d_model=256, warmup_steps=100)
            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_loss_fn=train_loss_fn,
                eval_loss_fn=eval_loss_fn,
                train_loader=loader,
                val_loader=loader,
                tgt_tokenizer=tgt_tok,
                config={"model": {"arch": "transformer"}},
                device="cpu",
                checkpoint_dir=Path(tmp_dir) / "ckpt",
                output_dir=Path(tmp_dir) / "out",
                use_amp=False,
                max_decode_len=12,
                show_progress=False,
            )
            val_stats = trainer.validate(max_batches=1)
            self.assertIn("val_loss", val_stats)
            self.assertIn("val_bleu", val_stats)
            self.assertEqual(val_stats["val_num_sentences"], 4)

    def test_suppress_unk_flag_for_transformer_greedy_beam_and_dataloader(self) -> None:
        torch.manual_seed(42)
        model = build_transformer(
            src_vocab_size=32,
            tgt_vocab_size=32,
            d_model=32,
            num_heads=4,
            num_layers=2,
            d_ff=64,
            dropout=0.0,
            tie_output_projection=False,
        )
        with torch.no_grad():
            model.output_projection.weight.zero_()
            assert model.output_projection.bias is not None
            model.output_projection.bias.fill_(-100.0)
            model.output_projection.bias[UNK_ID] = 100.0
            model.output_projection.bias[5] = 50.0
            model.output_projection.bias[6] = 40.0

        src_ids = torch.tensor([[5, 6, 7], [8, 9, PAD_ID]], dtype=torch.long)
        res_allow_g = greedy_decode_transformer(model, src_ids, max_len=4, suppress_unk=False)
        res_allow_b = beam_search_transformer(model, src_ids, beam_size=2, max_len=4, suppress_unk=False)
        self.assertEqual(res_allow_g.token_ids, [[UNK_ID] * 4, [UNK_ID] * 4])
        self.assertEqual(res_allow_b.token_ids, [[UNK_ID] * 4, [UNK_ID] * 4])

        res_block_g = greedy_decode_transformer(model, src_ids, max_len=4, suppress_unk=True)
        res_block_b = beam_search_transformer(model, src_ids, beam_size=2, max_len=4, suppress_unk=True)
        self.assertEqual(res_block_g.token_ids, [[5] * 4, [5] * 4])
        self.assertEqual(res_block_b.token_ids, [[5] * 4, [5] * 4])

        class _SimpleTok:
            pad_id = PAD_ID
            bos_id = BOS_ID
            eos_id = EOS_ID
            unk_id = UNK_ID

            def encode(self, text: str, add_special_tokens: bool = True, max_len: int | None = None) -> list[int]:
                ids = [5, 6]
                if add_special_tokens:
                    ids = [BOS_ID] + ids + [EOS_ID]
                return ids[:max_len] if max_len else ids

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(
                    "<unk>" if i == UNK_ID else f"w{i}"
                    for i in ids
                    if not (skip_special_tokens and i in (PAD_ID, BOS_ID, EOS_ID))
                )

        tok: Any = _SimpleTok()
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            (p / "val.en").write_text("hello world\n", encoding="utf-8")
            (p / "val.vi").write_text("xin chao\n", encoding="utf-8")
            ds = TranslationDataset(p / "val.en", p / "val.vi", tok, tok, max_len=16)
            loader = create_dataloader(ds, batch_size=1, shuffle=False)
            out_allow = translate_dataloader(model, loader, tok, strategy="greedy", max_len=3, suppress_unk=False)
            out_block = translate_dataloader(model, loader, tok, strategy="greedy", max_len=3, suppress_unk=True)
            self.assertFalse(out_allow["suppress_unk"])
            self.assertTrue(out_block["suppress_unk"])
            self.assertEqual(out_allow["predictions"][0], "<unk> <unk> <unk>")
            self.assertEqual(out_block["predictions"][0], "w5 w5 w5")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Kiem thu Transformer Decoding (Greedy & Beam Search) ===")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTransformerDecoding)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
