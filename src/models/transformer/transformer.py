"""Complete Transformer architecture implemented from scratch in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.tokenizer import (
    BOS_ID,
    DEFAULT_VOCAB_SIZE,
    EOS_ID,
    PAD_ID,
)
from src.models.transformer.attention import MultiHeadAttention
from src.models.transformer.embeddings import ScaledEmbedding
from src.models.transformer.feed_forward import PositionWiseFeedForward
from src.models.transformer.layers import SublayerConnection
from src.models.transformer.masks import (
    create_masks,
    create_padding_mask,
    create_target_mask,
)
from src.models.transformer.positional_encoding import SinusoidalPositionalEncoding

DEFAULT_D_MODEL = 256
DEFAULT_NUM_HEADS = 4
DEFAULT_NUM_LAYERS = 4
DEFAULT_D_FF = 1024
DEFAULT_DROPOUT = 0.2
DEFAULT_MAX_LEN = 512
DEFAULT_ACTIVATION = "relu"
DEFAULT_NORM_FIRST = False
DEFAULT_NORM_EPS = 1e-5
DEFAULT_TIE_OUTPUT_PROJECTION = True


def _validate_positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} phai la so nguyen duong > 0, nhan duoc {value!r}")


def _validate_bool(value: bool, name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} phai la bool, nhan duoc {value!r}")


class EncoderLayer(nn.Module):
    """Single Transformer Encoder block: Self-Attention + Position-wise FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = DEFAULT_DROPOUT,
        activation: str = DEFAULT_ACTIVATION,
        norm_first: bool = DEFAULT_NORM_FIRST,
        norm_eps: float = DEFAULT_NORM_EPS,
        bias: bool = True,
        store_attn: bool = False,
    ) -> None:
        super().__init__()
        _validate_bool(bias, "bias")
        _validate_bool(store_attn, "store_attn")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            store_attn=store_attn,
        )
        self.ffn = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            bias=bias,
        )
        self.self_attn_sublayer = SublayerConnection(
            d_model=d_model,
            dropout=dropout,
            norm_first=norm_first,
            eps=norm_eps,
        )
        self.ffn_sublayer = SublayerConnection(
            d_model=d_model,
            dropout=dropout,
            norm_first=norm_first,
            eps=norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode source sequence `(B, S, d_model)` and return `(output, self_attn_weights)`."""
        attn_holder: list[torch.Tensor] = []

        def _self_attn_block(h: torch.Tensor) -> torch.Tensor:
            out, weights = self.self_attn(h, h, h, mask=src_mask, store_attn=store_attn)
            attn_holder.append(weights)
            return out

        h = self.self_attn_sublayer(x, _self_attn_block)
        out = self.ffn_sublayer(h, self.ffn)
        return out, attn_holder[0]


class DecoderLayer(nn.Module):
    """Single Transformer Decoder block: Masked Self-Attention + Cross-Attention + FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = DEFAULT_DROPOUT,
        activation: str = DEFAULT_ACTIVATION,
        norm_first: bool = DEFAULT_NORM_FIRST,
        norm_eps: float = DEFAULT_NORM_EPS,
        bias: bool = True,
        store_attn: bool = False,
    ) -> None:
        super().__init__()
        _validate_bool(bias, "bias")
        _validate_bool(store_attn, "store_attn")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            store_attn=store_attn,
        )
        self.cross_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            store_attn=store_attn,
        )
        self.ffn = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            bias=bias,
        )
        self.self_attn_sublayer = SublayerConnection(
            d_model=d_model,
            dropout=dropout,
            norm_first=norm_first,
            eps=norm_eps,
        )
        self.cross_attn_sublayer = SublayerConnection(
            d_model=d_model,
            dropout=dropout,
            norm_first=norm_first,
            eps=norm_eps,
        )
        self.ffn_sublayer = SublayerConnection(
            d_model=d_model,
            dropout=dropout,
            norm_first=norm_first,
            eps=norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode target `(B, T, d_model)` given `enc_output (B, S, d_model)`."""
        if enc_output.ndim != 3:
            raise ValueError(
                f"enc_output phai la tensor 3D (B, S, d_model), nhan shape {tuple(enc_output.shape)}"
            )
        if enc_output.size(0) != x.size(0):
            raise ValueError(
                f"Batch size cua x ({x.size(0)}) va enc_output ({enc_output.size(0)}) khong khop"
            )
        if enc_output.size(-1) != self.d_model:
            raise ValueError(
                f"Chieu cuoi cua enc_output phai bang d_model={self.d_model}, nhan {enc_output.size(-1)}"
            )

        self_attn_holder: list[torch.Tensor] = []
        cross_attn_holder: list[torch.Tensor] = []

        def _masked_self_attn_block(h: torch.Tensor) -> torch.Tensor:
            out, weights = self.self_attn(h, h, h, mask=tgt_mask, store_attn=store_attn)
            self_attn_holder.append(weights)
            return out

        def _cross_attn_block(h: torch.Tensor) -> torch.Tensor:
            out, weights = self.cross_attn(
                h, enc_output, enc_output, mask=src_mask, store_attn=store_attn
            )
            cross_attn_holder.append(weights)
            return out

        h = self.self_attn_sublayer(x, _masked_self_attn_block)
        h = self.cross_attn_sublayer(h, _cross_attn_block)
        out = self.ffn_sublayer(h, self.ffn)
        return out, self_attn_holder[0], cross_attn_holder[0]


class TransformerEncoder(nn.Module):
    """Stack of `N` Transformer Encoder layers with optional Pre-LN final norm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float = DEFAULT_DROPOUT,
        activation: str = DEFAULT_ACTIVATION,
        norm_first: bool = DEFAULT_NORM_FIRST,
        norm_eps: float = DEFAULT_NORM_EPS,
        bias: bool = True,
        store_attn: bool = False,
    ) -> None:
        super().__init__()
        _validate_positive_int(num_layers, "num_layers")
        _validate_bool(norm_first, "norm_first")

        self.num_layers = num_layers
        self.norm_first = norm_first
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                    norm_eps=norm_eps,
                    bias=bias,
                    store_attn=store_attn,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm: nn.LayerNorm | None = (
            nn.LayerNorm(d_model, eps=norm_eps) if norm_first else None
        )

    def forward(
        self,
        x: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self_attns: list[torch.Tensor] = []
        h = x
        for layer in self.layers:
            h, attn_w = layer(h, src_mask=src_mask, store_attn=store_attn)
            self_attns.append(attn_w)
        if self.final_norm is not None:
            h = self.final_norm(h)
        return h, self_attns


class TransformerDecoder(nn.Module):
    """Stack of `N` Transformer Decoder layers with optional Pre-LN final norm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        dropout: float = DEFAULT_DROPOUT,
        activation: str = DEFAULT_ACTIVATION,
        norm_first: bool = DEFAULT_NORM_FIRST,
        norm_eps: float = DEFAULT_NORM_EPS,
        bias: bool = True,
        store_attn: bool = False,
    ) -> None:
        super().__init__()
        _validate_positive_int(num_layers, "num_layers")
        _validate_bool(norm_first, "norm_first")

        self.num_layers = num_layers
        self.norm_first = norm_first
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                    norm_eps=norm_eps,
                    bias=bias,
                    store_attn=store_attn,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm: nn.LayerNorm | None = (
            nn.LayerNorm(d_model, eps=norm_eps) if norm_first else None
        )

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        self_attns: list[torch.Tensor] = []
        cross_attns: list[torch.Tensor] = []
        h = x
        for layer in self.layers:
            h, self_w, cross_w = layer(
                h,
                enc_output,
                tgt_mask=tgt_mask,
                src_mask=src_mask,
                store_attn=store_attn,
            )
            self_attns.append(self_w)
            cross_attns.append(cross_w)
        if self.final_norm is not None:
            h = self.final_norm(h)
        return h, self_attns, cross_attns


class Transformer(nn.Module):
    """End-to-end Sequence-to-Sequence Transformer implemented from scratch."""

    def __init__(
        self,
        src_vocab_size: int = DEFAULT_VOCAB_SIZE,
        tgt_vocab_size: int = DEFAULT_VOCAB_SIZE,
        d_model: int = DEFAULT_D_MODEL,
        num_heads: int = DEFAULT_NUM_HEADS,
        num_encoder_layers: int = DEFAULT_NUM_LAYERS,
        num_decoder_layers: int = DEFAULT_NUM_LAYERS,
        d_ff: int = DEFAULT_D_FF,
        dropout: float = DEFAULT_DROPOUT,
        max_len: int = DEFAULT_MAX_LEN,
        activation: str = DEFAULT_ACTIVATION,
        norm_first: bool = DEFAULT_NORM_FIRST,
        norm_eps: float = DEFAULT_NORM_EPS,
        bias: bool = True,
        tie_output_projection: bool = DEFAULT_TIE_OUTPUT_PROJECTION,
        pad_id: int = PAD_ID,
        bos_id: int = BOS_ID,
        eos_id: int = EOS_ID,
        store_attn: bool = False,
    ) -> None:
        super().__init__()
        _validate_positive_int(num_encoder_layers, "num_encoder_layers")
        _validate_positive_int(num_decoder_layers, "num_decoder_layers")
        _validate_bool(bias, "bias")
        _validate_bool(norm_first, "norm_first")
        _validate_bool(tie_output_projection, "tie_output_projection")
        _validate_bool(store_attn, "store_attn")

        for scalar_val, scalar_name in (
            (pad_id, "pad_id"),
            (bos_id, "bos_id"),
            (eos_id, "eos_id"),
        ):
            if not isinstance(scalar_val, int) or isinstance(scalar_val, bool) or scalar_val < 0:
                raise ValueError(
                    f"{scalar_name} phai la so nguyen >= 0, nhan duoc {scalar_val!r}"
                )

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.d_ff = d_ff
        self.dropout_rate = dropout
        self.max_len = max_len
        self.activation = activation
        self.norm_first = norm_first
        self.tie_output_projection = tie_output_projection
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.store_attn = store_attn

        self.src_embedding = ScaledEmbedding(
            vocab_size=src_vocab_size, d_model=d_model, pad_id=pad_id
        )
        self.tgt_embedding = ScaledEmbedding(
            vocab_size=tgt_vocab_size, d_model=d_model, pad_id=pad_id
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, dropout=dropout, max_len=max_len
        )
        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            norm_eps=norm_eps,
            bias=bias,
            store_attn=store_attn,
        )
        self.decoder = TransformerDecoder(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_decoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            norm_eps=norm_eps,
            bias=bias,
            store_attn=store_attn,
        )
        self.output_projection = nn.Linear(d_model, tgt_vocab_size, bias=bias)
        self._init_output_projection()

    def _init_output_projection(self) -> None:
        if self.tie_output_projection:
            # Share weight pointer with tgt_embedding without overwriting N(0, d_model^-0.5) & pad row
            self.output_projection.weight = self.tgt_embedding.embedding.weight
        else:
            nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode source token IDs `(B, S)` into `(enc_output, src_mask)`."""
        if src_mask is None:
            src_mask = create_padding_mask(src_ids, pad_id=self.pad_id)
        src_x = self.pos_encoding(self.src_embedding(src_ids))
        enc_output, _ = self.encoder(src_x, src_mask=src_mask, store_attn=store_attn)
        return enc_output, src_mask

    def decode(
        self,
        tgt_input_ids: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode target token IDs `(B, T)` conditioned on `enc_output` into `(logits, last_cross_attn)`."""
        if tgt_mask is None:
            tgt_mask = create_target_mask(tgt_input_ids, pad_id=self.pad_id)
        tgt_x = self.pos_encoding(self.tgt_embedding(tgt_input_ids))
        dec_output, _, cross_attns = self.decoder(
            tgt_x,
            enc_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
            store_attn=store_attn,
        )
        logits = self.output_projection(dec_output)
        return logits, cross_attns[-1]

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_input_ids: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        store_attn: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full Teacher-Forcing forward pass returning `(logits, last_cross_attn)`."""
        if src_mask is None and tgt_mask is None:
            src_mask, tgt_mask = create_masks(src_ids, tgt_input_ids, pad_id=self.pad_id)
        enc_output, resolved_src_mask = self.encode(
            src_ids, src_mask=src_mask, store_attn=store_attn
        )
        logits, last_cross_attn = self.decode(
            tgt_input_ids,
            enc_output,
            tgt_mask=tgt_mask,
            src_mask=resolved_src_mask,
            store_attn=store_attn,
        )
        return logits, last_cross_attn

    def get_attention_maps(self) -> dict[str, list[torch.Tensor | None]]:
        """Collect stored `last_attn_weights` from all Encoder and Decoder layers."""
        encoder_layers: list[EncoderLayer] = list(self.encoder.layers)  # type: ignore[arg-type]
        decoder_layers: list[DecoderLayer] = list(self.decoder.layers)  # type: ignore[arg-type]
        return {
            "encoder_self": [layer.self_attn.last_attn_weights for layer in encoder_layers],
            "decoder_self": [layer.self_attn.last_attn_weights for layer in decoder_layers],
            "decoder_cross": [layer.cross_attn.last_attn_weights for layer in decoder_layers],
        }

    def parameter_breakdown(self) -> dict[str, int]:
        """Return trainable parameter counts grouped by submodule (counting unique params)."""
        src_emb_params = sum(p.numel() for p in self.src_embedding.parameters())
        tgt_emb_params = sum(p.numel() for p in self.tgt_embedding.parameters())
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        dec_params = sum(p.numel() for p in self.decoder.parameters())
        if self.tie_output_projection:
            proj_params = (
                self.output_projection.bias.numel()
                if self.output_projection.bias is not None
                else 0
            )
        else:
            proj_params = sum(p.numel() for p in self.output_projection.parameters())

        return {
            "src_embedding": src_emb_params,
            "tgt_embedding": tgt_emb_params,
            "encoder": enc_params,
            "decoder": dec_params,
            "output_projection": proj_params,
            "total": sum(p.numel() for p in self.parameters()),
        }


def build_transformer(
    src_vocab_size: int = DEFAULT_VOCAB_SIZE,
    tgt_vocab_size: int = DEFAULT_VOCAB_SIZE,
    d_model: int = DEFAULT_D_MODEL,
    num_heads: int = DEFAULT_NUM_HEADS,
    num_layers: int = DEFAULT_NUM_LAYERS,
    num_encoder_layers: int | None = None,
    num_decoder_layers: int | None = None,
    d_ff: int = DEFAULT_D_FF,
    dropout: float = DEFAULT_DROPOUT,
    max_len: int = DEFAULT_MAX_LEN,
    activation: str = DEFAULT_ACTIVATION,
    norm_first: bool = DEFAULT_NORM_FIRST,
    norm_eps: float = DEFAULT_NORM_EPS,
    bias: bool = True,
    tie_output_projection: bool = DEFAULT_TIE_OUTPUT_PROJECTION,
    pad_id: int = PAD_ID,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    store_attn: bool = False,
) -> Transformer:
    """Factory assembling a complete Transformer from hyperparameter config."""
    enc_layers = num_layers if num_encoder_layers is None else num_encoder_layers
    dec_layers = num_layers if num_decoder_layers is None else num_decoder_layers
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        d_ff=d_ff,
        dropout=dropout,
        max_len=max_len,
        activation=activation,
        norm_first=norm_first,
        norm_eps=norm_eps,
        bias=bias,
        tie_output_projection=tie_output_projection,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        store_attn=store_attn,
    )
