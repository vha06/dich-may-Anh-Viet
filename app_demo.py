"""Local web demo server for En-Vi NMT (Transformer Pre-LN, Seq2Seq Bi-LSTM & Ablations)."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from scripts.train import build_model_from_config, load_config, resolve_device
from src.data.preprocess import clean_text
from src.data.tokenizer import DEFAULT_MAX_SEQ_LEN, BaseTokenizer, load_tokenizer
from src.evaluation.decode import (
    beam_search_seq2seq,
    beam_search_transformer,
    greedy_decode_seq2seq,
    greedy_decode_transformer,
)

REPO_ROOT = Path(__file__).resolve().parent
DEMO_HTML_PATH = REPO_ROOT / "demo" / "index.html"
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

MAX_INPUT_CHARS = 2000

_CONTRACTION_RE = re.compile(r"([A-Za-z])('(s|re|ve|ll|d|m)|n't)\b", re.IGNORECASE)
_SPACE_PUNCT_RE = re.compile(r'([()\[\]"{}?!;:])')
_COMMA_RE = re.compile(r"(?<!\d),(?!\d)|(?<=\d),(?!\d)|(?<!\d),(?=\d)")
_PERIOD_RE = re.compile(r"(?<!\d)\.(?!\d)|(?<=\d)\.(?!\d)|(?<!\d)\.(?=\d)")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DemoModelSpec:
    """Metadata for a model selectable in the web demo UI."""

    key: str
    label: str
    group: str
    config_relpath: str
    checkpoint_relpath: str
    fallback_checkpoint_relpath: str | None = None
    default_beam_size: int = 4
    default_length_penalty: float = 0.6


DEMO_MODELS: tuple[DemoModelSpec, ...] = (
    DemoModelSpec(
        key="transformer_preln",
        label="Transformer Pre-LN (4L/4H · 11.48M · 27.93 BLEU)",
        group="Mô hình chính",
        config_relpath="configs/transformer_small_preln.yaml",
        checkpoint_relpath="transformer_small_preln/best_model.pt",
    ),
    DemoModelSpec(
        key="baseline_lstm",
        label="Seq2Seq Bi-LSTM + Luong (26.31M · 27.19 BLEU)",
        group="Mô hình cơ sở",
        config_relpath="configs/baseline_lstm.yaml",
        checkpoint_relpath="hung_baseline_lstm/baseline_lstm_best.pt",
        fallback_checkpoint_relpath="baseline_lstm/baseline_lstm_best.pt",
    ),
    DemoModelSpec(
        key="transformer_ablation_postln",
        label="Ablation #1: Controlled Post-LN (11.48M · 27.01 BLEU)",
        group="Biến thể Ablation",
        config_relpath="configs/ablation/transformer_ablation_postln.yaml",
        checkpoint_relpath="ablation/postln/best_model.pt",
    ),
    DemoModelSpec(
        key="transformer_ablation_heads1",
        label="Ablation #2: Single-Head h=1 (11.48M · 27.38 BLEU)",
        group="Biến thể Ablation",
        config_relpath="configs/ablation/transformer_ablation_heads1.yaml",
        checkpoint_relpath="ablation/heads1/best_model.pt",
    ),
    DemoModelSpec(
        key="transformer_ablation_layers2",
        label="Ablation #3: Shallow 2L (7.79M · 26.68 BLEU)",
        group="Biến thể Ablation",
        config_relpath="configs/ablation/transformer_ablation_layers2.yaml",
        checkpoint_relpath="ablation/layers2/best_model.pt",
    ),
    DemoModelSpec(
        key="transformer_postln_collapse",
        label="Post-LN gốc — Sụp đổ Epoch 8 (5.53 val BLEU)",
        group="Đối chứng chẩn đoán",
        config_relpath="configs/transformer_small.yaml",
        checkpoint_relpath="transformer_small_postln_collapse/best_model.pt",
    ),
)

DEMO_MODEL_BY_KEY: dict[str, DemoModelSpec] = {m.key: m for m in DEMO_MODELS}


def normalize_en_for_iwslt(text: str) -> str:
    """Normalize natural English text to IWSLT'15 Moses-style spacing before BPE."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    cleaned = _CONTRACTION_RE.sub(r"\1 \2", cleaned)
    cleaned = _SPACE_PUNCT_RE.sub(r" \1 ", cleaned)
    cleaned = _COMMA_RE.sub(" , ", cleaned)
    cleaned = _PERIOD_RE.sub(" . ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def detokenize_vi_display(text: str) -> str:
    """Clean punctuation spacing in decoded Vietnamese text for readable display."""
    out = html.unescape(text)
    out = re.sub(r"\s+([,.!?;:)\]])", r"\1", out)
    out = re.sub(r"([(\[])\s+", r"\1", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


class TranslationEngine:
    """Thread-safe lazy checkpoint loader and En->Vi translator."""

    def __init__(
        self,
        *,
        data_dir: Path = DEFAULT_DATA_DIR,
        checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
        device: str = "auto",
    ) -> None:
        self.data_dir = data_dir
        self.checkpoints_dir = checkpoints_dir
        self.device = resolve_device(device)
        self.gpu_name = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )
        self._lock = threading.Lock()
        self._tokenizers: tuple[BaseTokenizer, BaseTokenizer] | None = None
        self._models: dict[str, tuple[nn.Module, str, int]] = {}

    def _resolve_checkpoint_path(self, spec: DemoModelSpec) -> Path:
        primary = self.checkpoints_dir / spec.checkpoint_relpath
        if primary.exists() or not spec.fallback_checkpoint_relpath:
            return primary
        fallback = self.checkpoints_dir / spec.fallback_checkpoint_relpath
        return fallback if fallback.exists() else primary

    def _ensure_tokenizers(self) -> tuple[BaseTokenizer, BaseTokenizer]:
        if self._tokenizers is None:
            tok_dir = self.data_dir / "tokenizer"
            en_path = tok_dir / "bpe_en.json"
            vi_path = tok_dir / "bpe_vi.json"
            if not en_path.exists() or not vi_path.exists():
                raise FileNotFoundError(
                    "Thieu file BPE tokenizer trong data/tokenizer/. "
                    "Hay chay: python scripts/download_data.py"
                )
            self._tokenizers = (
                load_tokenizer(en_path, tokenizer_type="bpe"),
                load_tokenizer(vi_path, tokenizer_type="bpe"),
            )
        return self._tokenizers

    def _load_model(self, model_key: str) -> tuple[nn.Module, str, int]:
        if model_key in self._models:
            return self._models[model_key]
        if model_key not in DEMO_MODEL_BY_KEY:
            raise KeyError(f"Mo hinh khong hop le: {model_key!r}")

        spec = DEMO_MODEL_BY_KEY[model_key]
        ckpt_path = self._resolve_checkpoint_path(spec)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay checkpoint cho '{model_key}' tai {ckpt_path}. "
                "Hay chay: python scripts/download_models.py"
            )

        cfg_path = REPO_ROOT / spec.config_relpath
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = load_config(cfg_path) if cfg_path.exists() else payload["config"]
        model = build_model_from_config(cfg).to(self.device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        arch = str(cfg.get("model", {}).get("arch", "transformer")).strip().lower()
        max_len = int(
            cfg.get("decoding", {}).get(
                "max_len", cfg.get("data", {}).get("max_len", DEFAULT_MAX_SEQ_LEN)
            )
        )
        bundle = (model, arch, max_len)
        self._models[model_key] = bundle
        return bundle

    def preload(self, model_keys: list[str]) -> None:
        with self._lock:
            self._ensure_tokenizers()
            for key in model_keys:
                self._load_model(key)

    def list_models(self) -> dict[str, Any]:
        models_out: list[dict[str, Any]] = []
        for spec in DEMO_MODELS:
            ckpt_path = self._resolve_checkpoint_path(spec)
            models_out.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "group": spec.group,
                    "available": ckpt_path.exists(),
                    "loaded": spec.key in self._models,
                    "default_beam_size": spec.default_beam_size,
                    "default_length_penalty": spec.default_length_penalty,
                }
            )
        return {
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "models": models_out,
        }

    def translate(
        self,
        *,
        text: str,
        model_key: str = "transformer_preln",
        strategy: str = "beam",
        beam_size: int = 4,
        length_penalty: float = 0.6,
    ) -> dict[str, Any]:
        """Translate English input (single or multi-line) to Vietnamese."""
        if not text or not text.strip():
            raise ValueError("Vui long nhap cau tieng Anh can dich.")
        if len(text) > MAX_INPUT_CHARS:
            raise ValueError(f"Doan van ban qua dai (toi da {MAX_INPUT_CHARS} ky tu).")
        if strategy not in ("beam", "greedy"):
            raise ValueError("Chien luoc giai ma phai la 'beam' hoac 'greedy'.")

        resolved_beam = 1 if strategy == "greedy" else max(1, min(int(beam_size), 10))
        resolved_lp = 0.0 if strategy == "greedy" else max(0.0, min(float(length_penalty), 3.0))

        with self._lock:
            src_tok, tgt_tok = self._ensure_tokenizers()
            model, arch, max_len = self._load_model(model_key)

            raw_lines = text.splitlines()
            norm_lines: list[str] = []
            raw_vi_lines: list[str] = []
            display_vi_lines: list[str] = []
            total_src_tokens = 0
            total_tgt_tokens = 0

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                for line in raw_lines:
                    norm = normalize_en_for_iwslt(line)
                    if not norm:
                        norm_lines.append("")
                        raw_vi_lines.append("")
                        display_vi_lines.append("")
                        continue

                    norm_lines.append(norm)
                    src_ids_list = src_tok.encode(norm, add_special_tokens=True, max_len=max_len)
                    total_src_tokens += len(src_ids_list)
                    src_tensor = torch.tensor([src_ids_list], dtype=torch.long, device=self.device)
                    src_lengths = torch.tensor([len(src_ids_list)], dtype=torch.long, device=self.device)

                    is_tf = "transformer" in arch
                    if strategy == "greedy":
                        res = (
                            greedy_decode_transformer(
                                model, src_tensor, src_lengths=src_lengths, max_len=max_len
                            )
                            if is_tf
                            else greedy_decode_seq2seq(
                                model, src_tensor, src_lengths=src_lengths, max_len=max_len
                            )
                        )
                    else:
                        res = (
                            beam_search_transformer(
                                model,
                                src_tensor,
                                src_lengths=src_lengths,
                                beam_size=resolved_beam,
                                length_penalty=resolved_lp,
                                max_len=max_len,
                            )
                            if is_tf
                            else beam_search_seq2seq(
                                model,
                                src_tensor,
                                src_lengths=src_lengths,
                                beam_size=resolved_beam,
                                length_penalty=resolved_lp,
                                max_len=max_len,
                            )
                        )

                    out_ids = res.token_ids[0]
                    total_tgt_tokens += len(out_ids)
                    raw_vi = tgt_tok.decode(out_ids, skip_special_tokens=True)
                    raw_vi_lines.append(raw_vi)
                    display_vi_lines.append(detokenize_vi_display(raw_vi))

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        spec = DEMO_MODEL_BY_KEY[model_key]
        return {
            "translation": "\n".join(display_vi_lines).strip(),
            "raw_translation": "\n".join(raw_vi_lines).strip(),
            "normalized_input": "\n".join(norm_lines).strip(),
            "model_key": model_key,
            "model_label": spec.label,
            "strategy": strategy,
            "beam_size": resolved_beam,
            "length_penalty": resolved_lp,
            "device": str(self.device),
            "elapsed_ms": elapsed_ms,
            "src_tokens": total_src_tokens,
            "tgt_tokens": total_tgt_tokens,
        }


def make_request_handler(engine: TranslationEngine, html_path: Path = DEMO_HTML_PATH) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to the shared TranslationEngine."""

    class DemoRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            if not path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Khong tim thay giao dien: {path}"})
                return
            body = path.read_bytes()
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path_only = self.path.split("?", 1)[0]
            if path_only in ("/", "/index.html"):
                self._send_html(html_path)
            elif path_only == "/api/models":
                self._send_json(HTTPStatus.OK, engine.list_models())
            elif path_only == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "device": str(engine.device)})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint khong ton tai."})

        def do_POST(self) -> None:  # noqa: N802
            path_only = self.path.split("?", 1)[0]
            if path_only != "/api/translate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint khong ton tai."})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > 65536:
                    raise ValueError("Du lieu yeu cau khong hop le.")
                raw_body = self.rfile.read(content_len)
                data = json.loads(raw_body.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Noi dung JSON khong hop le.")

                result = engine.translate(
                    text=str(data.get("text", "")),
                    model_key=str(data.get("model", "transformer_preln")),
                    strategy=str(data.get("strategy", "beam")),
                    beam_size=int(data.get("beam_size", 4)),
                    length_penalty=float(data.get("length_penalty", 0.6)),
                )
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, KeyError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Loi may chu: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server stdout focused on startup & translation summary
            pass

    return DemoRequestHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Khoi chay giao dien web Demo Dich may Anh-Viet (Transformer & Seq2Seq Bi-LSTM)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dia chi bind may chu (mac dinh: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Cong HTTP (mac dinh: 7860).")
    parser.add_argument("--device", default="auto", help="Thiet bi suy luan ('auto', 'cuda', 'cpu').")
    parser.add_argument(
        "--preload",
        nargs="*",
        choices=list(DEMO_MODEL_BY_KEY.keys()),
        default=[],
        help="Nap san checkpoint vao bo nho ngay khi khoi dong.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Tu dong mo trinh duyet sau khi khoi dong may chu.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    engine = TranslationEngine(device=args.device)
    if args.preload:
        print(f"Dang nap san mo hinh: {', '.join(args.preload)} ...", flush=True)
        engine.preload(args.preload)

    handler_cls = make_request_handler(engine, html_path=DEMO_HTML_PATH)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}"
    print(f"=== Web Demo Dich may Anh-Viet ===", flush=True)
    print(f"Thiet bi : {engine.gpu_name} ({engine.device})", flush=True)
    print(f"Dia chi  : {url}", flush=True)
    print("Nhan Ctrl+C de dung may chu.", flush=True)

    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung may chu demo.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
