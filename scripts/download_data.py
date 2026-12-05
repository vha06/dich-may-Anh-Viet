"""Download the 15 IWSLT'15 En-Vi dataset & tokenizer files from Google Drive or raw files from Hugging Face."""

from __future__ import annotations

import argparse
import html
import http.cookiejar
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

DATASET_PAGE_URL = "https://huggingface.co/datasets/dtruong46me/standford-nmt-iwslt15"
BASE_URL = f"{DATASET_PAGE_URL}/resolve/main"
SPLITS = {
    "train": ("train.en", "train.vi"),
    "val (tst2012)": ("tst2012.en", "tst2012.vi"),
    "test (tst2013)": ("tst2013.en", "tst2013.vi"),
}
FILES = [fname for pair in SPLITS.values() for fname in pair]

PROCESSED_SPLITS = {
    "train": ("train.en", "train.vi"),
    "val": ("val.en", "val.vi"),
    "test": ("test.en", "test.vi"),
}
EXPECTED_PROCESSED_COUNTS = {
    "train": 131942,
    "val": 1553,
    "test": 1268,
}
TOKENIZER_FILES = ("bpe_en.json", "bpe_vi.json", "tokenizer_stats.json")
EXPECTED_VOCAB_SIZE = 8000
EXPECTED_MAX_SEQ_LEN = 128

GDRIVE_DATA_FOLDER_ID = "1yYbWmaTmuULMOcHO2tFqdEnII5Uwx62v"
GDRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{GDRIVE_DATA_FOLDER_ID}"
GDRIVE_SUBFOLDER_IDS = {
    "raw": "1GUchFC5DOqTu1N3mCUijSOZl53Otz95C",
    "processed": "1cy0FNV2WJAmVzbgGCmGeYS2IPLXlK17Z",
    "tokenizer": "1Qu315LOpQwnDG6beHw62WvEgkev7jjxD",
}

_CHUNK_SIZE = 65536
_MAX_HTML_BYTES = 512 * 1024
_USER_AGENT = "Mozilla/5.0"


@dataclass(frozen=True)
class DriveFileSpec:
    """Metadata and expected byte size for one file in the Google Drive Data folder."""

    subset: str
    filename: str
    file_id: str
    expected_size: int


GDRIVE_MANIFEST: tuple[DriveFileSpec, ...] = (
    # raw/ (6 files)
    DriveFileSpec("raw", "train.en", "18VH81121l7t3q2ZcbzGQMEi9Kb92id9N", 13603614),
    DriveFileSpec("raw", "train.vi", "1IYUapl1rlELATDmLQwdwHjddx8TD99Oh", 18074646),
    DriveFileSpec("raw", "tst2012.en", "1VrKabuAj6vhBDVu6uLEknmTcCH-RHqQV", 140250),
    DriveFileSpec("raw", "tst2012.vi", "1rj4uY73jk6BbLK2U4FGuYJ84ajFyJEu0", 188396),
    DriveFileSpec("raw", "tst2013.en", "10axcXdpZXdqBBfUc6xwZ93-SsktEFoVt", 132264),
    DriveFileSpec("raw", "tst2013.vi", "1bQeycEREfHizfBO6PHh-vg0U1fxv1P4m", 183855),
    # processed/ (6 files)
    DriveFileSpec("processed", "train.en", "1Vd7FrhJJHLV0zPGPlc03qISTwe_oVCga", 13140828),
    DriveFileSpec("processed", "train.vi", "17PdUcNEUU4tlxTJ3aVXOcw_VasKvs0GK", 17854568),
    DriveFileSpec("processed", "val.en", "1zxAhbJbdbCC6d732yj-UF5dH6AEenYa2", 137359),
    DriveFileSpec("processed", "val.vi", "1CzTeyLIKYJ7dUdVOf9b7k9mznG8mcR6b", 188626),
    DriveFileSpec("processed", "test.en", "1e-zp4qMP2DxL6PlRcec5Hhsqk4B-zniW", 129971),
    DriveFileSpec("processed", "test.vi", "1BlAvo9h8u5xeEhgFn7awuVtqDIPVR8jj", 184010),
    # tokenizer/ (3 files)
    DriveFileSpec("tokenizer", "bpe_en.json", "1XzZJaqFOdL_XiBBk9Pj0P5Ny946Fb9qz", 560337),
    DriveFileSpec("tokenizer", "bpe_vi.json", "1K9b-gIKvX02zFrW-cdosTxehGTsywA3F", 546585),
    DriveFileSpec("tokenizer", "tokenizer_stats.json", "1JBxBzbTKoIdOZXjFtYYajn-qiLLulVWL", 66014),
)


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


def download_file(url: str, dest: Path, force: bool = False, timeout: int = 60) -> bool:
    """Download a single file from URL to dest. Return True if downloaded, False if skipped."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_dest.open("wb") as out_f:
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                out_f.write(chunk)
        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise
    return True


def _build_gdrive_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )


def download_gdrive_file(
    spec: DriveFileSpec,
    dest: Path,
    force: bool = False,
    timeout: int = 60,
    opener: urllib.request.OpenerDirector | None = None,
) -> bool:
    """Download a public Google Drive file and verify byte length. Return True if downloaded."""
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
                        f"{spec.subset}/{spec.filename} (id={spec.file_id})."
                    )
            else:
                confirm_url = None
                written = 0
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

        if confirm_url is not None:
            with _open(confirm_url) as resp2:
                content_type2 = resp2.headers.get("Content-Type", "")
                first_chunk2 = resp2.read(_CHUNK_SIZE)
                if _is_html_response(content_type2, first_chunk2):
                    raise RuntimeError(
                        f"Google Drive van tra ve trang HTML sau buoc xac nhan cho "
                        f"{spec.subset}/{spec.filename} (id={spec.file_id})."
                    )
                written = 0
                with tmp_dest.open("wb") as out_f:
                    if first_chunk2:
                        out_f.write(first_chunk2)
                        written += len(first_chunk2)
                    while True:
                        chunk = resp2.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        written += len(chunk)

        if written != spec.expected_size:
            raise ValueError(
                f"Kich thuoc tep khong khop cho {spec.subset}/{spec.filename}: "
                f"nhan {written:,} bytes, ky vong {spec.expected_size:,} bytes."
            )

        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise
    return True


def count_lines(path: Path) -> int:
    """Count lines in a UTF-8 text file using splitlines() to match text parsing."""
    with path.open("r", encoding="utf-8") as f:
        return len(f.read().splitlines())


def verify_raw_files(raw_dir: Path) -> None:
    """Verify all 6 raw files exist, are non-empty, and have matching En-Vi line counts."""
    print("\n=== Kiem tra tinh toan ven du lieu goc (data/raw) ===")
    print(f"{'Split':<16} {'File':<14} {'Size (KB)':>12} {'Lines':>10}")
    print("-" * 56)

    for split_name, (en_name, vi_name) in SPLITS.items():
        en_path = raw_dir / en_name
        vi_path = raw_dir / vi_name
        if not en_path.exists() or not vi_path.exists():
            raise FileNotFoundError(f"Thieu file cho tap {split_name}: {en_name} / {vi_name}")

        en_lines = count_lines(en_path)
        vi_lines = count_lines(vi_path)
        en_kb = en_path.stat().st_size / 1024
        vi_kb = vi_path.stat().st_size / 1024

        print(f"{split_name:<16} {en_name:<14} {en_kb:>12.1f} {en_lines:>10,}")
        print(f"{'':<16} {vi_name:<14} {vi_kb:>12.1f} {vi_lines:>10,}")

        if en_lines != vi_lines:
            raise ValueError(
                f"So dong khong khop o tap {split_name}: {en_name}={en_lines}, {vi_name}={vi_lines}"
            )
        if en_lines == 0:
            raise ValueError(f"Tap {split_name} bi rong (0 dong).")

    print("-" * 56)
    print("OK: Tat ca 6 file raw hop le va so dong Anh-Viet khop nhau 100%.")


def verify_processed_files(processed_dir: Path, check_expected_counts: bool = True) -> None:
    """Verify all 6 processed files exist, have matching En-Vi lines, and match expected counts."""
    print("\n=== Kiem tra tinh toan ven du lieu sach (data/processed) ===")
    print(f"{'Split':<16} {'File':<14} {'Size (KB)':>12} {'Lines':>10}")
    print("-" * 56)

    for split_name, (en_name, vi_name) in PROCESSED_SPLITS.items():
        en_path = processed_dir / en_name
        vi_path = processed_dir / vi_name
        if not en_path.exists() or not vi_path.exists():
            raise FileNotFoundError(
                f"Thieu file processed cho tap {split_name}: {en_name} / {vi_name}"
            )

        en_lines = count_lines(en_path)
        vi_lines = count_lines(vi_path)
        en_kb = en_path.stat().st_size / 1024
        vi_kb = vi_path.stat().st_size / 1024

        print(f"{split_name:<16} {en_name:<14} {en_kb:>12.1f} {en_lines:>10,}")
        print(f"{'':<16} {vi_name:<14} {vi_kb:>12.1f} {vi_lines:>10,}")

        if en_lines != vi_lines:
            raise ValueError(
                f"So dong processed khong khop o tap {split_name}: "
                f"{en_name}={en_lines}, {vi_name}={vi_lines}"
            )
        if en_lines == 0:
            raise ValueError(f"Tap processed {split_name} bi rong (0 dong).")
        if check_expected_counts and split_name in EXPECTED_PROCESSED_COUNTS:
            expected = EXPECTED_PROCESSED_COUNTS[split_name]
            if en_lines != expected:
                raise ValueError(
                    f"So dong processed o tap {split_name} la {en_lines:,}, "
                    f"ky vong {expected:,}."
                )

    print("-" * 56)
    print("OK: Tat ca 6 file processed hop le va khop chinh xac so dong.")


def verify_tokenizer_files(tokenizer_dir: Path) -> None:
    """Verify BPE tokenizer JSON files and tokenizer_stats.json integrity and schema."""
    print("\n=== Kiem tra tinh toan ven tokenizer (data/tokenizer) ===")
    print(f"{'File':<24} {'Size (KB)':>12} {'Summary':>20}")
    print("-" * 60)

    for fname in TOKENIZER_FILES:
        fpath = tokenizer_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Thieu file tokenizer: {fpath}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        kb = fpath.stat().st_size / 1024

        if fname in ("bpe_en.json", "bpe_vi.json"):
            vocab = data.get("model", {}).get("vocab")
            if not isinstance(vocab, dict) or len(vocab) != EXPECTED_VOCAB_SIZE:
                actual = len(vocab) if isinstance(vocab, dict) else "invalid"
                raise ValueError(
                    f"{fname}: kich thuoc vocab={actual}, ky vong {EXPECTED_VOCAB_SIZE}."
                )
            summary = f"vocab={len(vocab):,}"
        else:
            cfg = data.get("config", {})
            vocab_size = cfg.get("vocab_size")
            max_seq_len = cfg.get("max_seq_len")
            if vocab_size != EXPECTED_VOCAB_SIZE or max_seq_len != EXPECTED_MAX_SEQ_LEN:
                raise ValueError(
                    f"{fname}: config khong khop (vocab_size={vocab_size}, max_seq_len={max_seq_len})."
                )
            summary = f"max_len={max_seq_len}"

        print(f"{fname:<24} {kb:>12.1f} {summary:>20}")

    print("-" * 60)
    print("OK: Tat ca 3 file tokenizer JSON hop le (vocab_size=8,000, max_seq_len=128).")


def _resolve_subset_dir(subset: str, data_dir: Path, raw_dir_override: Path | None) -> Path:
    if subset == "raw" and raw_dir_override is not None:
        return raw_dir_override
    return data_dir / subset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tai 15 tep du lieu & tokenizer IWSLT'15 En-Vi tu Google Drive "
            "(mac dinh) hoac 6 tep tho tu Hugging Face."
        )
    )
    parser.add_argument(
        "--source",
        choices=("gdrive", "hf"),
        default="gdrive",
        help="Nguon tai du lieu: 'gdrive' (15 tep: raw, processed, tokenizer) hoac 'hf' (6 tep raw).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thu muc goc chua raw/, processed/, tokenizer/ (mac dinh: <repo>/data).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Ghi de thu muc luu du lieu tho (uu tien hon --data-dir/raw cho tap raw).",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=("raw", "processed", "tokenizer"),
        default=None,
        help="Chon nhom tep can tai (mac dinh voi gdrive: raw processed tokenizer; voi hf: raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tai lai ngay ca khi tep da ton tai dung kich thuoc.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Bo qua buoc kiem tra toan ven sau khi tai.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Timeout cho moi yeu cau HTTP tinh bang giay (mac dinh: 60).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    subsets: list[str] = args.subsets or (
        ["raw", "processed", "tokenizer"] if args.source == "gdrive" else ["raw"]
    )
    # Deduplicate while preserving order
    subsets = list(dict.fromkeys(subsets))

    if args.source == "hf":
        unsupported = [s for s in subsets if s != "raw"]
        if unsupported:
            print(
                f"[LOI] Nguon 'hf' chi cung cap nhom 'raw', khong ho tro: {', '.join(unsupported)}. "
                "Hay dung --source gdrive.",
                file=sys.stderr,
            )
            return 2

        raw_dir = _resolve_subset_dir("raw", args.data_dir, args.raw_dir)
        print(f"Nguon: Hugging Face ({DATASET_PAGE_URL})")
        print(f"Thu muc luu du lieu tho: {raw_dir.resolve()}")
        total = len(FILES)
        for idx, filename in enumerate(FILES, start=1):
            url = f"{BASE_URL}/{filename}"
            dest = raw_dir / filename
            try:
                downloaded = download_file(url, dest, force=args.force, timeout=args.timeout)
                status = "Da tai xong" if downloaded else "Da ton tai (bo qua)"
                print(f"[{idx}/{total}] [{status}] raw/{filename} ({dest.stat().st_size:,} bytes)")
            except (urllib.error.URLError, OSError) as exc:
                print(f"[LOI] Khong the tai {url}: {exc}", file=sys.stderr)
                return 1

        if not args.skip_verify:
            try:
                verify_raw_files(raw_dir)
            except (FileNotFoundError, ValueError) as exc:
                print(f"[LOI] Kiem tra toan ven that bai: {exc}", file=sys.stderr)
                return 1
        return 0

    selected_specs = [spec for spec in GDRIVE_MANIFEST if spec.subset in subsets]
    print(f"Nguon: Google Drive ({GDRIVE_FOLDER_URL})")
    print(f"Thu muc du lieu goc: {args.data_dir.resolve()}")
    if args.raw_dir is not None and "raw" in subsets:
        print(f"Thu muc raw ghi de: {args.raw_dir.resolve()}")

    downloaded_count = 0
    skipped_count = 0
    total = len(selected_specs)

    for idx, spec in enumerate(selected_specs, start=1):
        subset_dir = _resolve_subset_dir(spec.subset, args.data_dir, args.raw_dir)
        dest = subset_dir / spec.filename
        try:
            downloaded = download_gdrive_file(
                spec, dest, force=args.force, timeout=args.timeout
            )
            if downloaded:
                downloaded_count += 1
                status = "Da tai xong"
            else:
                skipped_count += 1
                status = "Da ton tai (bo qua)"
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(
                f"[{idx:>2}/{total}] [{status}] {spec.subset}/{spec.filename:<20} "
                f"({dest.stat().st_size:>10,} bytes | {size_mb:>5.2f} MB)"
            )
        except (urllib.error.URLError, RuntimeError, ValueError, OSError) as exc:
            print(
                f"[LOI] Khong the tai {spec.subset}/{spec.filename} (id={spec.file_id}): {exc}",
                file=sys.stderr,
            )
            return 1

    print(
        f"\nTong ket: {total} tep ({downloaded_count} tai moi, {skipped_count} bo qua da co san)."
    )

    if not args.skip_verify:
        try:
            if "raw" in subsets:
                verify_raw_files(_resolve_subset_dir("raw", args.data_dir, args.raw_dir))
            if "processed" in subsets:
                verify_processed_files(_resolve_subset_dir("processed", args.data_dir, args.raw_dir))
            if "tokenizer" in subsets:
                verify_tokenizer_files(_resolve_subset_dir("tokenizer", args.data_dir, args.raw_dir))
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(f"[LOI] Kiem tra toan ven that bai: {exc}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
