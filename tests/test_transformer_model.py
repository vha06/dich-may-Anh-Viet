"""Unit, integration, and sanity-overfit tests for the complete Transformer model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from src.data.dataset import TranslationDataset, create_dataloader
from src.data.tokenizer import BOS_ID, EOS_ID, PAD_ID, load_tokenizer
from src.models.transformer import (
    DecoderLayer,
    EncoderLayer,
    Transformer,
    TransformerDecoder,
    TransformerEncoder,
    build_transformer,
    create_masks,
)
from src.training.losses import TranslationLoss
from src.training.schedulers import NoamScheduler
from src.training.trainer import build_forward_adapter


class TestTransformerModel(unittest.TestCase):
    """Test suite verifying Transformer layers, full architecture, weight tying, AMP, and learning."""

    def test_encoder_and_decoder_layers_shapes_params_and_store_attn(self) -> None:
        torch.manual_seed(42)
        d_model, num_heads, d_ff = 256, 4, 1024
        x_enc = torch.randn(2, 7, d_model)
        x_dec = torch.randn(2, 5, d_model)
        src_ids = torch.tensor([[5, 6, 7, 8, 0, 0, 0], [9, 10, 11, 0, 0, 0, 0]])
        tgt_ids = torch.tensor([[2, 12, 13, 0, 0], [2, 14, 15, 16, 0]])
        src_mask, tgt_mask = create_masks(src_ids, tgt_ids, pad_id=PAD_ID)

        for norm_first in (False, True):
            enc_layer = EncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=0.2,
                norm_first=norm_first,
                store_attn=False,
            )
            dec_layer = DecoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=0.2,
                norm_first=norm_first,
                store_attn=False,
            )
            self.assertEqual(sum(p.numel() for p in enc_layer.parameters()), 789_760)
            self.assertEqual(sum(p.numel() for p in dec_layer.parameters()), 1_053_440)

            enc_out, enc_w = enc_layer(x_enc, src_mask=src_mask)
            self.assertEqual(tuple(enc_out.shape), (2, 7, d_model))
            self.assertEqual(tuple(enc_w.shape), (2, num_heads, 7, 7))
            self.assertEqual(enc_w.dtype, torch.float32)
            self.assertTrue(torch.allclose(enc_w.sum(dim=-1), torch.ones(2, num_heads, 7), atol=1e-5))
            self.assertIsNone(enc_layer.self_attn.last_attn_weights)

            dec_out, dec_self_w, dec_cross_w = dec_layer(
                x_dec, enc_out, tgt_mask=tgt_mask, src_mask=src_mask, store_attn=True
            )
            self.assertEqual(tuple(dec_out.shape), (2, 5, d_model))
            self.assertEqual(tuple(dec_self_w.shape), (2, num_heads, 5, 5))
            self.assertEqual(tuple(dec_cross_w.shape), (2, num_heads, 5, 7))
            self.assertIsNotNone(dec_layer.self_attn.last_attn_weights)
            self.assertIsNotNone(dec_layer.cross_attn.last_attn_weights)

    def test_transformer_param_milestones_weight_tying_and_pre_ln_final_norm(self) -> None:
        default_model = build_transformer()
        self.assertIsInstance(default_model, Transformer)
        self.assertIsInstance(default_model.encoder, TransformerEncoder)
        self.assertIsInstance(default_model.decoder, TransformerDecoder)
        self.assertFalse(default_model.norm_first)
        self.assertTrue(default_model.tie_output_projection)
        self.assertEqual(default_model.dropout_rate, 0.2)

        milestones = (
            (False, True, 11_476_800),
            (True, True, 11_477_824),
            (False, False, 13_524_800),
            (True, False, 13_525_824),
        )
        for norm_first, tie_proj, expected_total in milestones:
            model = build_transformer(norm_first=norm_first, tie_output_projection=tie_proj)
            stats = model.parameter_breakdown()
            self.assertEqual(stats["total"], expected_total)
            self.assertEqual(
                stats["src_embedding"]
                + stats["tgt_embedding"]
                + stats["encoder"]
                + stats["decoder"]
                + stats["output_projection"],
                stats["total"],
            )

            if norm_first:
                self.assertIsInstance(model.encoder.final_norm, nn.LayerNorm)
                self.assertIsInstance(model.decoder.final_norm, nn.LayerNorm)
            else:
                self.assertIsNone(model.encoder.final_norm)
                self.assertIsNone(model.decoder.final_norm)

            if tie_proj:
                self.assertIs(model.output_projection.weight, model.tgt_embedding.embedding.weight)
                self.assertTrue(torch.all(model.tgt_embedding.embedding.weight[PAD_ID] == 0.0))
                self.assertEqual(stats["output_projection"], 8_000)
            else:
                self.assertIsNot(
                    model.output_projection.weight, model.tgt_embedding.embedding.weight
                )
                self.assertEqual(stats["output_projection"], 256 * 8_000 + 8_000)

    def test_causal_invariance_and_encode_decode_equivalence_cpu_float32(self) -> None:
        torch.manual_seed(42)
        src_ids = torch.tensor([[5, 6, 7, 8, 0, 0], [9, 10, 11, 0, 0, 0]], dtype=torch.long)
        tgt_ids = torch.tensor([[2, 12, 13, 14, 15, 0], [2, 16, 17, 18, 0, 0]], dtype=torch.long)
        k_cutoff = 3
        tgt_future_pert = tgt_ids.clone()
        tgt_future_pert[:, k_cutoff:] = torch.tensor([[77, 88, 99], [44, 55, 66]])

        for norm_first in (False, True):
            model = build_transformer(
                src_vocab_size=128,
                tgt_vocab_size=128,
                d_model=64,
                num_heads=4,
                num_layers=4,
                d_ff=256,
                dropout=0.2,
                norm_first=norm_first,
            ).cpu()
            model.eval()

            logits, cross_attn = model(src_ids, tgt_ids, store_attn=True)
            maps = model.get_attention_maps()
            logits_future, _ = model(src_ids, tgt_future_pert)

            # Future tokens never leak into logits[:, :k_cutoff, :]
            self.assertTrue(torch.equal(logits[:, :k_cutoff, :], logits_future[:, :k_cutoff, :]))

            # Auto-masking encode() -> decode() matches forward() bit-for-bit
            enc_out, auto_src_mask = model.encode(src_ids)
            dec_logits, dec_cross_attn = model.decode(tgt_ids, enc_out, src_mask=auto_src_mask)
            dec_logits_auto_tgt, _ = model.decode(tgt_ids, enc_out)
            self.assertEqual(tuple(dec_logits_auto_tgt.shape), (2, 6, 128))
            self.assertTrue(torch.equal(logits, dec_logits))
            self.assertTrue(torch.equal(cross_attn, dec_cross_attn))

            # Source <pad> columns in cross-attention and future positions in dec self-attn == 0.0
            self.assertTrue(torch.all(cross_attn[0, :, :, 4:] == 0.0))
            self.assertTrue(torch.all(cross_attn[1, :, :, 3:] == 0.0))
            self.assertEqual(len(maps["decoder_self"]), 4)
            upper = torch.triu(torch.ones((6, 6), dtype=torch.bool), diagonal=1)
            for layer_self in maps["decoder_self"]:
                assert layer_self is not None
                self.assertTrue(torch.all(layer_self[:, :, upper] == 0.0))

    def test_trainer_adapter_loss_noam_scheduler_and_pad_gradients(self) -> None:
        torch.manual_seed(42)
        src_ids = torch.tensor([[5, 6, 7, 8, 0], [9, 10, 11, 0, 0]], dtype=torch.long)
        tgt_in = torch.tensor([[BOS_ID, 12, 13, 14, 0], [BOS_ID, 15, 16, 0, 0]], dtype=torch.long)
        tgt_out = torch.tensor([[12, 13, 14, EOS_ID, 0], [15, 16, EOS_ID, 0, 0]], dtype=torch.long)
        batch = {
            "src_ids": src_ids,
            "src_lengths": torch.tensor([4, 3]),
            "tgt_input_ids": tgt_in,
            "tgt_output_ids": tgt_out,
            "tgt_lengths": torch.tensor([4, 3]),
        }

        for tie_proj in (True, False):
            model = build_transformer(
                src_vocab_size=64,
                tgt_vocab_size=64,
                d_model=64,
                num_heads=4,
                num_layers=2,
                d_ff=128,
                dropout=0.2,
                tie_output_projection=tie_proj,
            )
            adapter = build_forward_adapter(model)
            loss_fn = TranslationLoss(pad_id=PAD_ID, label_smoothing=0.1)
            optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
            scheduler = NoamScheduler(optimizer, d_model=64, warmup_steps=100)

            model.train()
            optimizer.zero_grad()
            logits = adapter(model, batch, 1.0)
            self.assertEqual(tuple(logits.shape), (2, 5, 64))

            loss, num_tokens = loss_fn(logits, tgt_out)
            self.assertGreater(num_tokens, 0)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()

            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                assert param.grad is not None
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(float(param.grad.abs().sum().item()), 0.0, name)

            # Check embedding PAD_ID row gradient split
            assert model.src_embedding.embedding.weight.grad is not None
            self.assertTrue(
                torch.all(model.src_embedding.embedding.weight.grad[PAD_ID] == 0.0)
            )
            assert model.tgt_embedding.embedding.weight.grad is not None
            if not tie_proj:
                self.assertTrue(
                    torch.all(model.tgt_embedding.embedding.weight.grad[PAD_ID] == 0.0)
                )

            optimizer.step()
            scheduler.step()
            self.assertGreater(optimizer.param_groups[0]["lr"], 0.0)

    def test_amp_bfloat16_attention_maps_and_validation_errors(self) -> None:
        torch.manual_seed(42)
        src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
        tgt_in = torch.tensor([[2, 11, 12], [2, 13, 0]], dtype=torch.long)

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
                store_attn=False,
            )
            model.eval()
            _, _ = model(src_ids, tgt_in)
            maps_off = model.get_attention_maps()
            for branch in ("encoder_self", "decoder_self", "decoder_cross"):
                self.assertEqual(len(maps_off[branch]), 2)
                self.assertTrue(all(item is None for item in maps_off[branch]))

            _, _ = model(src_ids, tgt_in, store_attn=True)
            maps_on = model.get_attention_maps()
            for branch in ("encoder_self", "decoder_self", "decoder_cross"):
                for item in maps_on[branch]:
                    self.assertIsNotNone(item)
                    assert item is not None
                    self.assertFalse(item.requires_grad)

            # AMP bfloat16 check on CPU and CUDA
            model_bf16 = model.to(torch.bfloat16)
            logits_cpu, cross_cpu = model_bf16(src_ids, tgt_in)
            self.assertEqual(logits_cpu.dtype, torch.bfloat16)
            self.assertEqual(cross_cpu.dtype, torch.float32)
            self.assertTrue(torch.isfinite(logits_cpu).all())

            if torch.cuda.is_available():
                model_cuda = build_transformer(
                    src_vocab_size=64,
                    tgt_vocab_size=64,
                    d_model=64,
                    num_heads=4,
                    num_layers=2,
                    d_ff=128,
                    norm_first=norm_first,
                ).cuda()
                model_cuda.eval()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_cuda, cross_cuda = model_cuda(src_ids.cuda(), tgt_in.cuda())
                self.assertEqual(logits_cuda.dtype, torch.bfloat16)
                self.assertEqual(cross_cuda.dtype, torch.float32)
                self.assertTrue(torch.isfinite(logits_cuda).all())

        # Validation checks
        for bad_kwargs in (
            {"num_encoder_layers": 0},
            {"num_decoder_layers": -1},
            {"d_model": 64, "num_heads": 5},
            {"max_len": 0},
            {"tie_output_projection": "yes"},
            {"pad_id": -1},
        ):
            with self.assertRaises(ValueError):
                build_transformer(**bad_kwargs)  # type: ignore[arg-type]

        dec_layer = DecoderLayer(d_model=32, num_heads=4, d_ff=64)
        with self.assertRaises(ValueError):
            dec_layer(torch.randn(2, 4, 32), torch.randn(3, 5, 32))  # batch mismatch
        with self.assertRaises(ValueError):
            dec_layer(torch.randn(2, 4, 32), torch.randn(2, 5, 16))  # d_model mismatch

    def test_real_val_batch_integration_optional(self) -> None:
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
        batch = next(iter(create_dataloader(ds, batch_size=8, shuffle=False)))

        loss_fn = TranslationLoss(pad_id=PAD_ID, label_smoothing=0.1)
        for norm_first in (False, True):
            model = build_transformer(
                src_vocab_size=src_tok.vocab_size,
                tgt_vocab_size=tgt_tok.vocab_size,
                norm_first=norm_first,
            )
            adapter = build_forward_adapter(model)
            model.train()
            model.zero_grad()
            logits = adapter(model, batch, 1.0)
            self.assertEqual(
                tuple(logits.shape),
                (8, batch["tgt_input_ids"].size(1), tgt_tok.vocab_size),
            )
            loss, _ = loss_fn(logits, batch["tgt_output_ids"])
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            assert model.src_embedding.embedding.weight.grad is not None
            self.assertTrue(
                torch.all(model.src_embedding.embedding.weight.grad[PAD_ID] == 0.0)
            )

    def test_overfit_sanity_check_mini_batch(self) -> None:
        torch.manual_seed(42)
        model = build_transformer(
            src_vocab_size=64,
            tgt_vocab_size=64,
            d_model=64,
            num_heads=4,
            num_layers=2,
            d_ff=128,
            dropout=0.0,
            norm_first=False,
            tie_output_projection=True,
        )
        loss_fn = TranslationLoss(pad_id=PAD_ID, label_smoothing=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

        src_ids = torch.tensor(
            [[10, 11, 12, 13, 14, PAD_ID], [20, 21, 22, 23, PAD_ID, PAD_ID]],
            dtype=torch.long,
        )
        tgt_in = torch.tensor(
            [[BOS_ID, 30, 31, 32, 33, PAD_ID], [BOS_ID, 40, 41, 42, PAD_ID, PAD_ID]],
            dtype=torch.long,
        )
        tgt_out = torch.tensor(
            [[30, 31, 32, 33, EOS_ID, PAD_ID], [40, 41, 42, EOS_ID, PAD_ID, PAD_ID]],
            dtype=torch.long,
        )

        model.train()
        losses: list[float] = []
        for _ in range(30):
            optimizer.zero_grad()
            logits, _ = model(src_ids, tgt_in)
            loss, _ = loss_fn(logits, tgt_out)
            losses.append(float(loss.item()))
            loss.backward()
            optimizer.step()

        initial_loss = losses[0]
        final_loss = losses[-1]
        self.assertLess(final_loss, initial_loss * 0.25)
        self.assertLess(final_loss, 0.6)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Kiem thu Transformer Architecture (Complete) ===")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTransformerModel)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
