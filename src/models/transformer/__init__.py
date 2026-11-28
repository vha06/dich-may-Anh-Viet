"""Transformer architecture modules implemented from scratch in PyTorch."""

from src.models.transformer.attention import (
    MultiHeadAttention,
    scaled_dot_product_attention,
)
from src.models.transformer.embeddings import ScaledEmbedding
from src.models.transformer.feed_forward import PositionWiseFeedForward
from src.models.transformer.layers import SublayerConnection
from src.models.transformer.masks import (
    create_causal_mask,
    create_masks,
    create_padding_mask,
    create_target_mask,
)
from src.models.transformer.positional_encoding import (
    PositionalEncoding,
    SinusoidalPositionalEncoding,
)
from src.models.transformer.transformer import (
    DecoderLayer,
    EncoderLayer,
    Transformer,
    TransformerDecoder,
    TransformerEncoder,
    build_transformer,
)

__all__ = [
    "DecoderLayer",
    "EncoderLayer",
    "MultiHeadAttention",
    "PositionWiseFeedForward",
    "PositionalEncoding",
    "ScaledEmbedding",
    "SinusoidalPositionalEncoding",
    "SublayerConnection",
    "Transformer",
    "TransformerDecoder",
    "TransformerEncoder",
    "build_transformer",
    "create_causal_mask",
    "create_masks",
    "create_padding_mask",
    "create_target_mask",
    "scaled_dot_product_attention",
]
