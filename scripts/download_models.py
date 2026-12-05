"""Download trained Transformer and Seq2Seq Bi-LSTM checkpoints from Google Drive."""

from __future__ import annotations

import argparse
import html
import http.cookiejar
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

GDRIVE_MODELS_FOLDER_ID = "18dF4z2NRytZ7Ngv_BOu4opATHHDt5uQR"
GDRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{GDRIVE_MODELS_FOLDER_ID}"
GDRIVE_SUBFOLDER_IDS = {
    "lstm": "16OAwC5qnLX9lukUsU2VBI1sTdfYDS7wG",
    "transformer": "1xrB2M6tTGCbysiuDIiiW35JqGKAOKXRx",
}

_CHUNK_SIZE = 256 * 1024
_PROGRESS_STEP_BYTES = 25 * 1024 * 1024
_MAX_HTML_BYTES = 512 * 1024
_USER_AGENT = "Mozilla/5.0"


@dataclass(frozen=True)
class ModelFileSpec:
    """Metadata and expected byte size for a public checkpoint in Google Drive."""

    key: str
    group: str
    relative_path: str
    drive_path: str
    file_id: str
    expected_size: int
    description: str


MODEL_MANIFEST: tuple[ModelFileSpec, ...] = (
    ModelFileSpec(
        key="baseline_lstm",
        group="lstm",
        relative_path="hung_baseline_lstm/baseline_lstm_best.pt",
        drive_path="Seq2Seq LSTM/baseline_lstm_best.pt",
        file_id="1B0-eptLr_jtiWn5RjckDoKxGmebkG0Ll",
        expected_size=315802225,
        description="Seq2Seq Bi-LSTM + Luong Attention (baseline)",
    ),
    ModelFileSpec(
        key="transformer_preln",
        group="transformer",
        relative_path="transformer_small_preln/best_model.pt",
        drive_path="Transformer/pre-ln/best_model.pt",
        file_id="14vdjUhRI6_I5JuN1oA_t8F9gsURvmsie",
        expected_size=137962618,
        description="Transformer Small Pre-LN (mo hinh chinh)",
    ),
    ModelFileSpec(
        key="transformer_postln_collapse",
        group="transformer",
        relative_path="transformer_small_postln_collapse/best_model.pt",
        drive_path="Transformer/postln_collapse/best_model.pt",
        file_id="1bsoZlbyQyiDXMZybHzU00jlCPAwzTs95",
        expected_size=137938986,
        description="Transformer Small Post-LN goc (sup do Epoch 8)",
    ),
    ModelFileSpec(
        key="transformer_ablation_postln",
        group="transformer",
        relative_path="ablation/postln/best_model.pt",
        drive_path="Transformer/post-ln/best_model.pt",
        file_id="1jjoRFvdLMWKwo9nel8A2lUwv-VDkJppz",
        expected_size=137945642,
        description="Ablation #1: Controlled Post-LN",
    ),
    ModelFileSpec(
        key="transformer_ablation_heads1",
        group="transformer",
        relative_path="ablation/heads1/best_model.pt",
        drive_path="Transformer/heads1/best_model.pt",
        file_id="1wrBTaBQDZe1CWd7F6fm1udzS3hYf1E3N",
        expected_size=137962426,
        description="Ablation #2: Single-Head (num_heads=1)",
    ),
    ModelFileSpec(
        key="transformer_ablation_layers2",
        group="transformer",
        relative_path="ablation/layers2/best_model.pt",
        drive_path="Transformer/layers2/best_model.pt",
        file_id="1jyvI4jIk1HSYZ1rGQVP62tb61KFIXx-z",
        expected_size=93621546,
        description="Ablation #3: Shallow Transformer (num_layers=2)",
    ),
)

MODEL_BY_KEY: dict[str, ModelFileSpec] = {spec.key: spec for spec in MODEL_MANIFEST}

MODEL_GROUPS: dict[str, tuple[str, ...]] = {
    "all": tuple(spec.key for spec in MODEL_MANIFEST),
    "main": ("baseline_lstm", "transformer_preln"),
    "lstm": ("baseline_lstm",),
    "transformer": tuple(spec.key for spec in MODEL_MANIFEST if spec.group == "transformer"),
    "ablation": (
        "transformer_ablation_postln",
        "transformer_ablation_heads1",
        "transformer_ablation_layers2",
    ),
}

MODEL_CHOICES: tuple[str, ...] = tuple(MODEL_GROUPS.keys()) + tuple(spec.key for spec in MODEL_MANIFEST)


class _DriveConfirmFormParser(HTMLParser):
    """Extract the action URL and hidden inputs from a Google Drive interstitial form."""

    def __init__(self) -> None:
        super().__init__()
        self._in_target_form = False
        self.action: str | None = None
        self.params: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag.lower() == "form":
            action = attr_map.get("action", "")
            form_id = attr_map.get("id", "")
            if form_id == "download-form" or "download" in action:
                self._in_target_form = True
                self.action = html.unescape(action)
                self.params = {}
        elif self._in_target_form and tag.lower() == "input":
            input_type = attr_map.get("type", "hidden").lower()
            name = attr_map.get("name", "")
            if name and input_type in ("hidden", "submit", "text", ""):
                self.params[name] = html.unescape(attr_map.get("value", ""))

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "form" and self._in_target_form:
            self._in_target_form = False


def build_gdrive_download_url(file_id: str) -> str:
    """Build the direct Google Drive usercontent download URL for a public file ID."""
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def _is_html_response(content_type: str, head: bytes) -> bool:
    """Return True if HTTP headers or leading bytes indicate an HTML interstitial/error page."""
    if "text/html" in content_type.lower():
        return True
    stripped = head.lstrip()[:64].lower()
    return stripped.startswith(b"<!doctype html") or stripped.startswith(b"<html")


def _extract_gdrive_confirm_url(html_text: str, file_id: str) -> str | None:
    """Parse a Google Drive confirmation HTML page and return the follow-up download URL."""
    parser = _DriveConfirmFormParser()
    parser.feed(html_text)
    parser.close()

    if parser.action:
        params = dict(parser.params)
        params.setdefault("id", file_id)
        params.setdefault("export", "download")
        query = urllib.parse.urlencode(params)
        sep = "&" if "?" in parser.action else "?"
        return f"{parser.action}{sep}{query}"

    confirm_match = re.search(r"confirm=([^&\"']+)", html_text)
    uuid_match = re.search(r"uuid=([^&\"']+)", html_text)
    if confirm_match or uuid_match:
        params = {"id": file_id, "export": "download"}
        if confirm_match:
            params["confirm"] = html.unescape(confirm_match.group(1))
        if uuid_match:
            params["uuid"] = html.unescape(uuid_match.group(1))
        return f"https://drive.usercontent.google.com/download?{urllib.parse.urlencode(params)}"

    return None


def _build_gdrive_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )


def _stream_response_to_file(
    resp,
    first_chunk: bytes,
    tmp_dest: Path,
    expected_size: int,
    label: str,
    show_progress: bool,
) -> int:
    """Stream an open HTTP response (already seeded with first_chunk) to tmp_dest."""
    written = 0
    next_report = _PROGRESS_STEP_BYTES

    def _report(current: int) -> None:
        if not show_progress or expected_size <= 0:
            return
        pct = min(100.0, current * 100.0 / expected_size)
        mb_done = current / (1024 * 1024)
        mb_total = expected_size / (1024 * 1024)
        print(f"  ... {label}: {mb_done:.1f}/{mb_total:.1f} MB ({pct:.0f}%)", flush=True)

    with tmp_dest.open("wb") as out_f:
        if first_chunk:
            out_f.write(first_chunk)
            written += len(first_chunk)
        while True:
            chunk = resp.read(_CHUNK_SIZE)
            if not chunk:
                break
            out_f.write(chunk)
            written += len(chunk)
            if show_progress and written >= next_report and written < expected_size:
                _report(written)
                next_report += _PROGRESS_STEP_BYTES

    return written


def download_gdrive_model(
    spec: ModelFileSpec,
    dest: Path,
    force: bool = False,
    timeout: int = 120,
    opener: urllib.request.OpenerDirector | None = None,
    show_progress: bool = True,
) -> bool:
    """Download a public Google Drive checkpoint and verify byte length. Return True if downloaded."""
    if not force and dest.exists() and dest.stat().st_size == spec.expected_size:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    active_opener = opener or _build_gdrive_opener()
    url = build_gdrive_download_url(spec.file_id)

    def _open(target_url: str):
        req = urllib.request.Request(target_url, headers={"User-Agent": _USER_AGENT})
        return active_opener.open(req, timeout=timeout)

    try:
        confirm_url: str | None = None
        written = 0
        with _open(url) as resp:
            content_type = resp.headers.get("Content-Type", "")
            first_chunk = resp.read(_CHUNK_SIZE)
            if _is_html_response(content_type, first_chunk):
                rest_html = resp.read(_MAX_HTML_BYTES - len(first_chunk))
                html_text = (first_chunk + rest_html).decode("utf-8", errors="replace")
                confirm_url = _extract_gdrive_confirm_url(html_text, spec.file_id)
                if not confirm_url:
                    raise RuntimeError(
                        f"Google Drive tra ve trang HTML thay vi tep cho "
                        f"{spec.key} ({spec.drive_path}, id={spec.file_id})."
                    )
            else:
                written = _stream_response_to_file(
                    resp, first_chunk, tmp_dest, spec.expected_size, spec.key, show_progress
                )

        if confirm_url is not None:
            with _open(confirm_url) as resp2:
                content_type2 = resp2.headers.get("Content-Type", "")
                first_chunk2 = resp2.read(_CHUNK_SIZE)
                if _is_html_response(content_type2, first_chunk2):
                    raise RuntimeError(
                        f"Google Drive van tra ve trang HTML sau buoc xac nhan cho "
                        f"{spec.key} ({spec.drive_path}, id={spec.file_id})."
                    )
                written = _stream_response_to_file(
                    resp2, first_chunk2, tmp_dest, spec.expected_size, spec.key, show_progress
                )

        if written != spec.expected_size:
            raise ValueError(
                f"Kich thuoc tep khong khop cho {spec.key} ({spec.relative_path}): "
                f"nhan {written:,} bytes, ky vong {spec.expected_size:,} bytes."
            )

        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise
    return True


def resolve_selected_models(selections: list[str] | None) -> list[ModelFileSpec]:
    """Expand group names and individual model keys in manifest order without duplicates."""
    tokens = selections or ["all"]
    selected_keys: set[str] = set()
    for token in tokens:
        if token in MODEL_GROUPS:
            selected_keys.update(MODEL_GROUPS[token])
        elif token in MODEL_BY_KEY:
            selected_keys.add(token)
        else:
            raise ValueError(f"Khoa mo hinh khong hop le: {token}")

    return [spec for spec in MODEL_MANIFEST if spec.key in selected_keys]


def verify_checkpoint_files(specs: list[ModelFileSpec], checkpoints_dir: Path) -> None:
    """Verify each checkpoint exists, matches exact expected size, and is a valid PyTorch ZIP."""
    print("\n=== Kiem tra tinh toan ven checkpoint mo hinh ===")
    print(f"{'Key':<30} {'Relative Path':<44} {'Size (MB)':>10} {'ZIP Entries':>12}")
    print("-" * 100)

    for spec in specs:
        fpath = checkpoints_dir / spec.relative_path
        if not fpath.exists():
            raise FileNotFoundError(f"Thieu file checkpoint {spec.key}: {fpath}")

        actual_size = fpath.stat().st_size
        if actual_size != spec.expected_size:
            raise ValueError(
                f"Kich thuoc khong khop cho {spec.key}: "
                f"{actual_size:,} bytes, ky vong {spec.expected_size:,} bytes."
            )

        if not zipfile.is_zipfile(fpath):
            raise ValueError(f"Tep {fpath} khong phai dinh dang PyTorch ZIP hop le.")

        with zipfile.ZipFile(fpath, "r") as zf:
            entries = zf.namelist()
            if not entries:
                raise ValueError(f"Tep {fpath} la file ZIP rong.")

        size_mb = actual_size / (1024 * 1024)
        print(f"{spec.key:<30} {spec.relative_path:<44} {size_mb:>10.2f} {len(entries):>12,}")

    print("-" * 100)
    print(f"OK: Tat ca {len(specs)} checkpoint hop le (dung kich thuoc va dinh dang PyTorch ZIP).")


def print_model_catalog() -> None:
    """Display all available model checkpoints and group shortcuts."""
    print(f"Nguon Google Drive: {GDRIVE_FOLDER_URL}")
    print("\nCac nhom (--models): all (6), main (2), lstm (1), transformer (5), ablation (3)\n")
    print(f"{'Key':<30} {'Drive Path':<38} {'Local Path':<44} {'Size (MB)':>10}")
    print("-" * 126)
    for spec in MODEL_MANIFEST:
        size_mb = spec.expected_size / (1024 * 1024)
        print(
            f"{spec.key:<30} {spec.drive_path:<38} "
            f"{'checkpoints/' + spec.relative_path:<44} {size_mb:>10.2f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tai tu dong cac checkpoint mo hinh Transformer va Seq2Seq Bi-LSTM tu Google Drive "
            "ve thu muc checkpoints/."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=["all"],
        help=(
            "Chon nhom hoac ten mo hinh can tai: all (6 file, mac dinh), main (2 file chinh), "
            "lstm, transformer, ablation, hoac ten key cu the."
        ),
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR,
        help="Thu muc luu checkpoint (mac dinh: <repo>/checkpoints).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tai lai ngay ca khi tep da ton tai dung kich thuoc.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Bo qua buoc kiem tra kich thuoc va dinh dang ZIP sau khi tai.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout cho moi yeu cau HTTP tinh bang giay (mac dinh: 120).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Liet ke danh sach cac mo hinh va duong dan dich roi thoat.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    if args.list:
        print_model_catalog()
        return 0

    try:
        selected_specs = resolve_selected_models(args.models)
    except ValueError as exc:
        print(f"[LOI] {exc}", file=sys.stderr)
        return 2

    checkpoints_dir: Path = args.checkpoints_dir
    print(f"Nguon: Google Drive ({GDRIVE_FOLDER_URL})")
    print(f"Thu muc luu checkpoint: {checkpoints_dir.resolve()}")

    downloaded_count = 0
    skipped_count = 0
    total = len(selected_specs)

    for idx, spec in enumerate(selected_specs, start=1):
        dest = checkpoints_dir / spec.relative_path
        try:
            downloaded = download_gdrive_model(
                spec,
                dest,
                force=args.force,
                timeout=args.timeout,
            )
            if downloaded:
                downloaded_count += 1
                status = "Da tai xong"
            else:
                skipped_count += 1
                status = "Da ton tai (bo qua)"
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(
                f"[{idx}/{total}] [{status}] {spec.relative_path:<44} "
                f"({dest.stat().st_size:>11,} bytes | {size_mb:>6.2f} MB)"
            )
        except (urllib.error.URLError, RuntimeError, ValueError, OSError) as exc:
            print(
                f"[LOI] Khong the tai {spec.key} ({spec.drive_path}, id={spec.file_id}): {exc}",
                file=sys.stderr,
            )
            return 1

    print(
        f"\nTong ket: {total} checkpoint ({downloaded_count} tai moi, {skipped_count} bo qua da co san)."
    )

    if not args.skip_verify:
        try:
            verify_checkpoint_files(selected_specs, checkpoints_dir)
        except (FileNotFoundError, ValueError, zipfile.BadZipFile) as exc:
            print(f"[LOI] Kiem tra toan ven that bai: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
