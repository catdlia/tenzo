#!/usr/bin/env python3
"""Anonymity, license/corpus-safety, metadata, and size checker for the release package.

Usage:
    python3 release/check_anonymity.py PACKAGE_DIR [--archive PACKAGE.tar.gz] [--max-mb 50]

Exits 0 iff zero violations are found and size limits pass.
"""
import argparse
import gzip
import io
import os
import pathlib
import re
import struct
import sys
import tarfile
import zlib

DEFAULT_MAX_BYTES = 50 * 1024 * 1024

TEXT_PATTERNS = [
    ("personal_name", re.compile(r"\billia\b", re.I)),
    ("account_login", re.compile(r"catdlia", re.I)),
    ("repo_name", re.compile(r"\btenzo\b", re.I)),
    ("unix_home_path", re.compile(r"/home/[A-Za-z0-9_.-]+")),
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9_.-]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("ide_project_path", re.compile(r"CLionProjects", re.I)),
    ("account_url", re.compile(r"(github|kaggle|huggingface)\.(com|co)/catdlia", re.I)),
    ("git_branch_ref", re.compile(r"(origin/)?(claude|agent2)/20\d{2}-\d{2}-\d{2}", re.I)),
    ("agent_dir_ref", re.compile(r"(\.agents/|\.claude/|CLAUDE\.md|ORIGINAL_REQUEST\.md|TENZO_WORKPLAN)", re.I)),
    ("assistant_name", re.compile(r"\b(antigravity|opencode)\b", re.I)),
    ("secret_hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("secret_gh_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("secret_file_ref", re.compile(r"(kaggle\.json|\.modal\.toml|(?<![A-Za-z0-9_])\.env\b)", re.I)),
    ("kaggle_dataset_ref", re.compile(r"tenzo-e13", re.I)),
]

FORBIDDEN_FILENAMES = re.compile(
    r"(^\.git$|^\.gitattributes$|^\.gitignore$|^\.agents$|^\.claude$|CLAUDE\.md$|\.ids$|\.npz$|\.gguf$|\.safetensors$|\.pt$|\.pth$|\.bin$|\.env$|kaggle\.json$)",
    re.I,
)

# Check PDF Info/XMP text fields for identifying strings
PDF_META_RE = re.compile(rb"/(Author|Creator|Producer|Subject|Title)\s*\(([^)]*)\)")
PDF_META_HEX_RE = re.compile(rb"/(Author|Creator|Producer|Subject|Title)\s*<([0-9A-Fa-f\s]*)>")

ALLOWED_TEXT_EXTS = {
    ".py", ".md", ".txt", ".csv", ".tsv", ".json", ".toml", ".yaml", ".yml",
    ".cfg", ".ini", ".sh", ".sty", ".tex", ".bib", "",
}


def decode_pdf_hex(raw: bytes) -> str:
    h = re.sub(rb"\s+", b"", raw)
    if len(h) % 2:
        h += b"0"
    try:
        b = bytes.fromhex(h.decode("ascii"))
    except ValueError:
        return ""
    if b.startswith(b"\xfe\xff"):
        return b[2:].decode("utf-16-be", errors="replace")
    return b.decode("latin-1", errors="replace")


def scan_text(label: str, text: str, violations: list, is_data: bool = False):
    for name, pat in TEXT_PATTERNS:
        m = pat.search(text)
        if m:
            line_no = text.count("\n", 0, m.start()) + 1
            snippet = m.group(0)[:80].replace("\n", " ")
            violations.append(f"{label}:{line_no}: [{name}] matched {snippet!r}")
    if is_data:
        # Guard against accidentally bundling multi-sentence corpus text in CSV/JSON.
        for i, line in enumerate(text.splitlines(), 1):
            if len(line) > 300 and line.count(" ") >= 35:
                # Ignore long JSON arrays of numbers or single-line JSON dicts of numeric metrics.
                if not re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}", line):
                    continue
                if re.search(r"\"(rule|description|license|note|source_url)\"", line):
                    continue
                # Check if line has a prose sentence outside JSON keys/numbers
                words = re.findall(r"[A-Za-z\u0400-\u04ff\u0370-\u03ff]{2,}", line)
                if len(words) >= 25:
                    violations.append(f"{label}:{i}: [possible_corpus_text] line has {len(words)} words ({len(line)} chars)")
                    break


def scan_pdf(label: str, data: bytes, violations: list):
    # Check raw header/uncompressed metadata
    for m in PDF_META_RE.finditer(data):
        key = m.group(1).decode("latin-1")
        val = m.group(2).decode("latin-1", errors="replace").strip()
        if val:
            if key in ("Author", "Creator", "Producer") and any(p.search(val) for _, p in TEXT_PATTERNS):
                violations.append(f"{label}: [pdf_metadata] /{key} contains identifying text {val!r}")
            elif key == "Author":
                violations.append(f"{label}: [pdf_metadata] non-empty /Author {val!r}")
            elif key in ("Creator", "Producer") and re.search(r"matplotlib|illia|home|users|python", val, re.I):
                violations.append(f"{label}: [pdf_metadata] non-empty /{key} {val!r}")
    for m in PDF_META_HEX_RE.finditer(data):
        key = m.group(1).decode("latin-1")
        val = decode_pdf_hex(m.group(2)).strip()
        if val:
            if key == "Author":
                violations.append(f"{label}: [pdf_metadata] non-empty /Author {val!r}")
            scan_text(f"{label}[/{key}]", val, violations)
    # Scan raw bytes as latin-1 for any leaked paths/names in uncompressed streams or XMP
    scan_text(f"{label}[raw]", data.decode("latin-1", errors="replace"), violations)
    # Also try inflating FlateDecode streams inside the PDF to catch compressed leaks
    pos = 0
    stream_idx = 0
    while True:
        s = data.find(b"stream", pos)
        if s == -1:
            break
        start = s + 6
        if data[start:start + 2] == b"\r\n":
            start += 2
        elif data[start:start + 1] in (b"\n", b"\r"):
            start += 1
        end = data.find(b"endstream", start)
        if end == -1:
            break
        chunk = data[start:end].rstrip(b"\r\n")
        pos = end + 9
        stream_idx += 1
        try:
            dec = zlib.decompress(chunk)
        except zlib.error:
            continue
        scan_text(f"{label}[stream{stream_idx}]", dec.decode("latin-1", errors="replace"), violations)


def scan_png(label: str, data: bytes, violations: list):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        violations.append(f"{label}: [invalid_png] bad PNG signature")
        return
    pos = 8
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        cdata = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype in (b"tEXt", b"iTXt", b"zTXt"):
            text = cdata.decode("latin-1", errors="replace")
            if ctype == b"zTXt" and b"\x00" in cdata:
                key, rest = cdata.split(b"\x00", 1)
                if len(rest) > 1:
                    try:
                        text = key.decode("latin-1") + ":" + zlib.decompress(rest[1:]).decode("utf-8", errors="replace")
                    except zlib.error:
                        pass
            violations.append(f"{label}: [png_metadata] chunk {ctype.decode()} present: {text[:80]!r}")


def scan_bytes(rel_path: str, data: bytes, violations: list):
    base = os.path.basename(rel_path)
    low = base.lower()
    if low.endswith(".gz") and not low.endswith(".tar.gz"):
        # Verify gzip header embeds no original filename and non-zero mtime
        if len(data) >= 10 and data[:2] == b"\x1f\x8b":
            flg = data[3]
            mtime = struct.unpack("<I", data[4:8])[0]
            if flg & 0x08:  # FNAME
                violations.append(f"{rel_path}: [gzip_metadata] gzip header contains embedded FNAME")
            if mtime != 0:
                violations.append(f"{rel_path}: [gzip_metadata] gzip header has non-zero mtime={mtime}")
        try:
            inner = gzip.decompress(data)
        except OSError as exc:
            violations.append(f"{rel_path}: [gzip_error] {exc}")
            return
        inner_name = rel_path[:-3]
        inner_ext = pathlib.Path(inner_name).suffix.lower()
        scan_text(f"{rel_path}[gunzip]", inner.decode("utf-8", errors="replace"), violations, is_data=inner_ext in (".csv", ".tsv", ".json"))
    elif low.endswith(".pdf"):
        scan_pdf(rel_path, data, violations)
    elif low.endswith(".png"):
        scan_png(rel_path, data, violations)
    else:
        ext = pathlib.Path(rel_path).suffix.lower()
        if ext in ALLOWED_TEXT_EXTS:
            text = data.decode("utf-8", errors="replace")
            is_data = ext in (".csv", ".tsv", ".json")
            scan_text(rel_path, text, violations, is_data=is_data)
        else:
            violations.append(f"{rel_path}: [unexpected_ext] unexpected file extension {ext!r}")


def check_dir(pkg_dir: pathlib.Path, max_bytes: int) -> tuple[int, int, list]:
    violations = []
    total_bytes = 0
    files_scanned = 0
    for root, dirs, files in os.walk(pkg_dir):
        for d in list(dirs):
            rel = os.path.relpath(os.path.join(root, d), pkg_dir)
            if FORBIDDEN_FILENAMES.search(d):
                violations.append(f"{rel}/: [forbidden_dir] disallowed directory name")
            scan_text(f"dirname:{rel}", rel, violations)
        for fn in sorted(files):
            full = pathlib.Path(root) / fn
            rel = os.path.relpath(full, pkg_dir)
            if full.is_symlink():
                violations.append(f"{rel}: [symlink] symlinks are not allowed")
                continue
            if FORBIDDEN_FILENAMES.search(fn):
                violations.append(f"{rel}: [forbidden_file] disallowed filename")
            scan_text(f"filename:{rel}", rel, violations)
            data = full.read_bytes()
            total_bytes += len(data)
            files_scanned += 1
            scan_bytes(rel, data, violations)
    if total_bytes > max_bytes:
        violations.append(f"<package>: [size_limit] unpacked size {total_bytes / (1024*1024):.2f} MiB exceeds {max_bytes / (1024*1024):.2f} MiB")
    return files_scanned, total_bytes, violations


def check_archive(archive_path: pathlib.Path, max_bytes: int) -> tuple[int, int, list]:
    violations = []
    raw = archive_path.read_bytes()
    if len(raw) > max_bytes:
        violations.append(f"{archive_path.name}: [size_limit] archive size {len(raw) / (1024*1024):.2f} MiB exceeds {max_bytes / (1024*1024):.2f} MiB")
    if len(raw) >= 10 and raw[:2] == b"\x1f\x8b":
        flg = raw[3]
        mtime = struct.unpack("<I", raw[4:8])[0]
        if flg & 0x08:
            violations.append(f"{archive_path.name}: [gzip_metadata] archive gzip header contains embedded FNAME")
        if mtime != 0:
            violations.append(f"{archive_path.name}: [gzip_metadata] archive gzip header has non-zero mtime={mtime}")
    count = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.uid != 0 or member.gid != 0 or member.uname or member.gname or member.mtime != 0:
                violations.append(f"archive:{member.name}: [tar_metadata] uid={member.uid} gid={member.gid} uname={member.uname!r} gname={member.gname!r} mtime={member.mtime}")
            if member.issym() or member.islnk():
                violations.append(f"archive:{member.name}: [symlink] links not allowed in archive")
                continue
            scan_text(f"archive_name:{member.name}", member.name, violations)
            base = os.path.basename(member.name.rstrip("/"))
            if base and FORBIDDEN_FILENAMES.search(base):
                violations.append(f"archive:{member.name}: [forbidden_file] disallowed entry in archive")
            if member.isfile():
                count += 1
                f = tf.extractfile(member)
                if f is not None:
                    scan_bytes(f"archive:{member.name}", f.read(), violations)
    return count, len(raw), violations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package_dir", type=pathlib.Path)
    ap.add_argument("--archive", type=pathlib.Path)
    ap.add_argument("--max-mb", type=float, default=50.0)
    a = ap.parse_args()
    max_bytes = int(a.max_mb * 1024 * 1024)
    if not a.package_dir.is_dir():
        print(f"ERROR: directory does not exist: {a.package_dir}", file=sys.stderr)
        return 2
    n_files, n_bytes, v_dir = check_dir(a.package_dir, max_bytes)
    violations = list(v_dir)
    print(f"DIR_FILES_SCANNED: {n_files}")
    print(f"UNPACKED_MB: {n_bytes / (1024 * 1024):.2f} MiB ({n_bytes} bytes)")
    if a.archive is not None:
        a_files, a_bytes, v_arch = check_archive(a.archive, max_bytes)
        violations.extend(v_arch)
        print(f"ARCHIVE_FILES_SCANNED: {a_files}")
        print(f"ARCHIVE_MB: {a_bytes / (1024 * 1024):.2f} MiB ({a_bytes} bytes)")
    print(f"VIOLATIONS: {len(violations)}")
    for v in violations:
        print("  FAIL:", v)
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
