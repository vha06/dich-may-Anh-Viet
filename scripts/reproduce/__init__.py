"""Modular reproduction suite for all tables and figures in the En-Vi NMT report."""

from __future__ import annotations

STAGES: tuple[str, ...] = ("core", "ablations", "qualitative", "benchmark")

__all__ = ["STAGES"]
