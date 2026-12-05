"""Central CLI orchestrator reproducing all report tables & figures with prediction caching."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.reproduce import STAGES
from scripts.reproduce.common import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
)
from scripts.reproduce.report_builder import build_summary_markdown
from scripts.reproduce.stage_ablations import run_stage_ablations
from scripts.reproduce.stage_benchmark import run_stage_benchmark
from scripts.reproduce.stage_core import run_stage_core
from scripts.reproduce.stage_qualitative import run_stage_qualitative


def resolve_stages(
    *,
    stages: Sequence[str] | None,
    run_all: bool,
    run_benchmark: bool,
) -> list[str]:
    """Resolve ordered list of stages to execute without duplicates."""
    if run_all:
        chosen = ["core", "ablations", "qualitative"]
        if run_benchmark:
            chosen.append("benchmark")
        return chosen

    selected = list(stages) if stages else ["core"]
    if run_benchmark and "benchmark" not in selected:
        selected.append("benchmark")
    return list(dict.fromkeys(selected))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tai tao toan bo so lieu & hinh anh trong bao cao Dich may Anh-Viet."
    )
    parser.add_argument(
        "--stage",
        nargs="+",
        choices=STAGES,
        default=None,
        help="Chon 1 hoac nhieu stage: core (Bang 2,3,4), ablations (Bang 7,8,9,10), qualitative (Hinh 2, Bang 11), benchmark (Bang 5,6).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Chay tuan tu core -> ablations -> qualitative (them --run-benchmark de do ca Bang 5,6).",
    )
    parser.add_argument(
        "--run-benchmark",
        action="store_true",
        help="Chay them stage benchmark (Bang 5 & 6, phu thuoc GPU phan cung).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thu muc xuat ket qua & prediction cache (mac dinh: <repo>/outputs/reproduce).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thu muc chua processed/ va tokenizer/ (mac dinh: <repo>/data).",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Thu muc chua checkpoints/ (mac dinh: <repo>/checkpoints).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Thiet bi suy luan ('auto', 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Giai ma lai tat ca ke ca khi da co file dich .txt trong cache.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=DEFAULT_BOOTSTRAP_SAMPLES,
        help="So mau Paired Bootstrap (mac dinh: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Seed co dinh cho SacreBLEU Paired Bootstrap (mac dinh: 12345).",
    )
    parser.add_argument(
        "--skip-vram-probe",
        action="store_true",
        help="Bo qua buoc do nhanh Peak VRAM o Bang 7.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=10,
        help="So batch warmup cho benchmark train (mac dinh: 10).",
    )
    parser.add_argument(
        "--bench-batches",
        type=int,
        default=120,
        help="So batch do phan tang cho benchmark train (mac dinh: 120).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    chosen_stages = resolve_stages(
        stages=args.stage,
        run_all=args.all,
        run_benchmark=args.run_benchmark,
    )

    print(f"Cac stage se chay: {', '.join(chosen_stages)}", flush=True)
    print(f"Thu muc ket qua & cache: {args.output_dir.resolve()}", flush=True)

    model_cache: dict[str, Any] = {}
    try:
        for stage in chosen_stages:
            if stage == "core":
                run_stage_core(
                    output_dir=args.output_dir,
                    data_dir=args.data_dir,
                    checkpoints_dir=args.checkpoints_dir,
                    device=args.device,
                    force=args.force,
                    n_bootstrap=args.bootstrap_samples,
                    bootstrap_seed=args.bootstrap_seed,
                    model_cache=model_cache,
                )
            elif stage == "ablations":
                run_stage_ablations(
                    output_dir=args.output_dir,
                    data_dir=args.data_dir,
                    checkpoints_dir=args.checkpoints_dir,
                    device=args.device,
                    force=args.force,
                    n_bootstrap=args.bootstrap_samples,
                    bootstrap_seed=args.bootstrap_seed,
                    skip_vram_probe=args.skip_vram_probe,
                    model_cache=model_cache,
                )
            elif stage == "qualitative":
                run_stage_qualitative(
                    output_dir=args.output_dir,
                    data_dir=args.data_dir,
                    checkpoints_dir=args.checkpoints_dir,
                    device=args.device,
                    force=args.force,
                    model_cache=model_cache,
                )
            elif stage == "benchmark":
                run_stage_benchmark(
                    output_dir=args.output_dir,
                    data_dir=args.data_dir,
                    checkpoints_dir=args.checkpoints_dir,
                    device=args.device,
                    warmup_batches=args.warmup_batches,
                    bench_batches=args.bench_batches,
                    model_cache=model_cache,
                )

        summary_path = build_summary_markdown(args.output_dir)
        print(f"\n[HOAN TAT] Da xuat bao cao tong hop tai: {summary_path}", flush=True)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[LOI] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
