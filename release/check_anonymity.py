#!/usr/bin/env python3
"""Anonymity, license/corpus-safety, metadata, and size checker for the release package.

Usage:
    python3 release/check_anonymity.py PACKAGE_DIR [--archive PACKAGE.tar.gz] [--repo REPO] [--max-mb 50]
    python3 release/check_anonymity.py --selftest [--repo REPO]

Exits 0 iff zero violations are found and size limits pass.
"""
import argparse
import collections
import gzip
import io
import os
import pathlib
import re
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import zlib

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_REPO = pathlib.Path(__file__).resolve().parent.parent

# Static patterns: (tag, regex on lowercased text, redact, mandatory lowercase substring needles).
TEXT_PATTERNS = [
    ("repo_name", re.compile(r"\btenzo\b"), False, ("tenzo",)),
    ("unix_home_path", re.compile(r"/home/[a-z0-9_.-]+"), False, ("/home/",)),
    ("macos_home_path", re.compile(r"/users/[a-z0-9_.-]+"), False, ("/users/",)),
    ("windows_user_path", re.compile(r"[a-z]:\\users\\"), False, ("\\users\\",)),
    ("ide_project_path", re.compile(r"clionprojects"), False, ("clionprojects",)),
    ("account_url", re.compile(r"(github|kaggle|huggingface)\.(com|co)/(?!google|facebook|microsoft|mistralai|qwen|allenai|unsloth|meta|insait|speakleash|leolm|cyfragovpl|opi-pg|bsc-lt|ibm-granite|huggingface|tiiuae|tinyllama|utter-project|datasets/(?:google|facebook)(?:/|$))[a-z0-9_.-]+"), False, ("github.c", "kaggle.c", "huggingface.c")),
    ("git_branch_ref", re.compile(r"(origin/)?(claude|agent2)/20\d{2}-\d{2}-\d{2}"), False, ("claude/20", "agent2/20")),
    ("internal_dir_name", re.compile(r"\b(bits_support|bits_main|core_3|data_9b|data_7b|bits_colab|colab)\b"), False, ("bits_support", "bits_main", "core_3", "data_9b", "data_7b", "bits_colab", "colab")),
    ("agent_dir_ref", re.compile(r"(\.agents/|\.claude/|claude\.md|original_request\.md|tenzo_workplan)"), False, (".agents/", ".claude/", "claude.md", "original_request.md", "tenzo_workplan")),
    ("assistant_name", re.compile(r"\b(antigravity|opencode)\b"), False, ("antigravity", "opencode")),
    ("machine_name", re.compile(r"\b(rpi4|tenzo-l4|tenzo-vm|tenzo-e13|i3-1215u|digitalocean)\b"), False, ("rpi4", "tenzo-l4", "tenzo-vm", "tenzo-e13", "i3-1215u", "digitalocean")),
    ("university_or_dept", re.compile(
        r"\b(kpi|ntuu|knu|lnu|ukma|ucu|khpi|lpnu|nure|sumdu|onu|dnu|chdtu|zntu)\b"
        r"|national\s+technical\s+university"
        r"|taras\s+shevchenko"
        r"|ivan\s+franko"
        r"|igor\s+sikorsky"
        r"|kyiv\s+polytechnic"
        r"|polytechnic\s+institute"
        r"|faculty\s+of\s+"
        r"|department\s+of\s+computer"
        r"|кафедр[аиуі]"
        r"|факультет[уі]?"
        r"|університет[уі]?"
        r"|політехнік[аиі]"
        r"|нту\s*кпі"
        r"|кну\s+ім"
    ), False, ("kpi", "ntuu", "knu", "lnu", "ukma", "ucu", "khpi", "lpnu", "nure", "sumdu", "onu", "dnu", "chdtu", "zntu", "national", "shevchenko", "franko", "sikorsky", "polytechnic", "faculty", "department", "кафедр", "факультет", "університет", "політехнік", "нту", "кну")),
    ("ipv4_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), False, None),
    ("secret_hf_token", re.compile(r"\bhf_[a-z0-9]{20,}\b"), True, ("hf_",)),
    ("secret_gh_token", re.compile(r"\bgh[pousr]_[a-z0-9]{20,}\b"), True, ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")),
    ("secret_file_ref", re.compile(r"(kaggle\.json|\.modal\.toml|(?<![a-z0-9_])\.env\b)"), False, ("kaggle.json", ".modal.toml", ".env")),
    ("kaggle_dataset_ref", re.compile(r"tenzo-e13"), False, ("tenzo-e13",)),
]

FORBIDDEN_FILENAMES = re.compile(
    r"(^\.git$|^\.gitattributes$|^\.gitignore$|^\.agents$|^\.claude$|CLAUDE\.md$|\.ids$|\.npz$|\.gguf$|\.safetensors$|\.pt$|\.pth$|\.bin$|\.env$|kaggle\.json$)",
    re.I,
)

PDF_META_RE = re.compile(rb"/(Author|Creator|Producer|Subject|Title)\s*\(([^)]*)\)")
PDF_META_HEX_RE = re.compile(rb"/(Author|Creator|Producer|Subject|Title)\s*<([0-9A-Fa-f\s]*)>")
# Matches 7-40 char hex tokens containing both a digit and a hex letter (exact, even when first letter is at index 3+).
HEX_MIX_RE = re.compile(r"(?<![0-9a-z])(?:(?=[0-9]+[a-f])|(?=[a-f]+[0-9]))[0-9a-f]{7,40}(?![0-9a-z])")

ALLOWED_TEXT_EXTS = {
    ".py", ".md", ".txt", ".csv", ".tsv", ".json", ".toml", ".yaml", ".yml",
    ".cfg", ".ini", ".sh", ".sty", ".tex", ".bib", "",
}

GENERIC_IDENTITY_WORDS = {
    "users", "noreply", "github", "gmail", "googlemail", "mail", "email",
    "localhost", "local", "root", "user", "admin", "none", "null", "unknown",
    "com", "net", "org", "edu", "gov",
}

DIGRAPHS = [
    ("shch", "щ"), ("sch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
    ("ch", "ч"), ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("ye", "є"),
    ("yi", "ї"), ("iu", "ю"), ("ia", "я"), ("ie", "є"), ("io", "ьо"),
    ("yo", "йо"), ("ii", "ій"),
]

SINGLE_UK = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "г", "i": "і", "j": "й", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з",
}


def translit_variants(token: str) -> set[str]:
    """Generate likely Ukrainian/Cyrillic transliterations of a Latin name token."""
    t = token.lower()
    if not t.isascii() or not t.isalpha():
        return set()
    out = set()
    for i_char, h_char in (("і", "г"), ("и", "г"), ("і", "х")):
        s = t
        buf = []
        idx = 0
        while idx < len(s):
            matched = False
            for lat, cyr in DIGRAPHS:
                if s.startswith(lat, idx):
                    buf.append(cyr)
                    idx += len(lat)
                    matched = True
                    break
            if not matched:
                ch = s[idx]
                if ch == "i":
                    buf.append(i_char)
                elif ch == "h":
                    buf.append(h_char)
                else:
                    buf.append(SINGLE_UK.get(ch, ch))
                idx += 1
        word = "".join(buf)
        if len(word) >= 3:
            out.add(word)
    # Also handle initial 'ia'/'ya' or terminal '-ia'/'-iya'/'-sky'/'-yi'
    extra = set()
    for w in out:
        if w.endswith("іи") or w.endswith("іа"):
            extra.add(w[:-1] + "я")
        if w.endswith("іі"):
            extra.add(w[:-2] + "ій")
        if w.endswith("иі"):
            extra.add(w[:-2] + "ий")
        if w.startswith("іллі"):
            extra.add("ілл" + w[4:])
    out.update(extra)
    return out


class ScanContext:
    def __init__(self, repo: pathlib.Path | None = None, extra_hostnames: tuple[str, ...] = ()):
        self.repo = repo
        self.commit_prefixes: dict[str, list[str]] = collections.defaultdict(list)
        self.dynamic_patterns: list[tuple[str, re.Pattern, bool, tuple[str, ...]]] = []
        self._load_repo_metadata(repo)
        self._load_hostnames(extra_hostnames)
        self.all_patterns = list(TEXT_PATTERNS) + list(self.dynamic_patterns)
        self.ipv4_gate = re.compile(r"\.\d{1,3}\.")

    def _load_repo_metadata(self, repo: pathlib.Path | None):
        if repo is None or not (repo / ".git").exists():
            return
        try:
            revs = subprocess.run(
                ["git", "-C", str(repo), "rev-list", "--all"],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            revs = []
        for h in revs:
            h = h.strip().lower()
            if len(h) == 40:
                self.commit_prefixes[h[:7]].append(h)

        try:
            raw_ids = subprocess.run(
                ["git", "-C", str(repo), "log", "--all", "--format=%an%n%ae%n%cn%n%ce"],
                capture_output=True, text=True, check=True,
            ).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            raw_ids = []

        emails = set()
        words = set()
        for line in raw_ids:
            line = line.strip()
            if not line:
                continue
            if "@" in line:
                emails.add(line.lower())
                local = line.split("@", 1)[0].lower()
                for part in re.split(r"[^a-z0-9\u0400-\u04ff]+", local):
                    if len(part) >= 4 and not part.isdigit() and part not in GENERIC_IDENTITY_WORDS:
                        words.add(part)
            else:
                for part in re.split(r"[^A-Za-z\u0400-\u04ff]+", line):
                    low = part.lower()
                    if len(low) >= 4 and low not in GENERIC_IDENTITY_WORDS:
                        words.add(low)

        # Expand Latin identity words to likely Cyrillic transliterations.
        cyr_words = set()
        for w in list(words):
            if any("\u0400" <= c <= "\u04ff" for c in w):
                cyr_words.add(w)
            else:
                cyr_words.update(translit_variants(w))

        for e in sorted(emails):
            self.dynamic_patterns.append(("personal_email", re.compile(re.escape(e)), True, (e,)))
        for w in sorted(w for w in words if w.isascii()):
            self.dynamic_patterns.append(("personal_identity_lat", re.compile(rf"\b{re.escape(w)}\b"), True, (w,)))
            if len(w) >= 5:
                self.dynamic_patterns.append(("personal_identity_lat", re.compile(re.escape(w)), True, (w,)))
        for w in sorted(cyr_words):
            stem = w[:-1] if len(w) >= 6 else w
            self.dynamic_patterns.append(("personal_identity_cyr", re.compile(rf"\b{re.escape(stem)}\w*"), True, (stem,)))

    def _load_hostnames(self, extra_hostnames: tuple[str, ...] = ()):
        hosts = {h.strip().lower() for h in extra_hostnames if len(h.strip()) >= 3}
        try:
            hn = socket.gethostname().strip()
            if len(hn) >= 3:
                hosts.add(hn.lower())
        except OSError:
            pass
        etc_hn = pathlib.Path("/etc/hostname")
        if etc_hn.is_file():
            try:
                hn = etc_hn.read_text(encoding="utf-8", errors="ignore").strip()
                if len(hn) >= 3:
                    hosts.add(hn.lower())
            except OSError:
                pass
        for h in sorted(hosts):
            if h in ("localhost", "localdomain", "debian", "ubuntu"):
                continue
            self.dynamic_patterns.append(("local_hostname", re.compile(rf"\b{re.escape(h)}\b"), True, (h,)))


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


def _check_commit_hashes(label: str, low_text: str, ctx: ScanContext, violations: list):
    if not ctx.commit_prefixes:
        return
    for m in HEX_MIX_RE.finditer(low_text):
        tok = m.group(0)
        if not (7 <= len(tok) <= 40):
            continue
        cands = ctx.commit_prefixes.get(tok[:7])
        if cands and any(full.startswith(tok) for full in cands):
            line_no = low_text.count("\n", 0, m.start()) + 1
            violations.append(f"{label}:{line_no}: [own_commit_hash] matched {tok[:12]!r}")
            break


def scan_text(label: str, text: str, ctx: ScanContext, violations: list, is_data: bool = False):
    low_text = text.lower()
    for name, pat, redact, needles in ctx.all_patterns:
        if needles is None:
            if not ctx.ipv4_gate.search(low_text):
                continue
        elif not any(n in low_text for n in needles):
            continue
        m = pat.search(low_text)
        if m:
            line_no = low_text.count("\n", 0, m.start()) + 1
            snippet = "<REDACTED>" if redact else repr(m.group(0)[:80].replace("\n", " "))
            violations.append(f"{label}:{line_no}: [{name}] matched {snippet}")
    _check_commit_hashes(label, low_text, ctx, violations)
    if is_data:
        for i, line in enumerate(text.splitlines(), 1):
            if len(line) > 300 and line.count(" ") >= 35:
                if not re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}", line):
                    continue
                if re.search(r"\"(rule|description|license|note|source_url)\"", line):
                    continue
                words = re.findall(r"[A-Za-z\u0400-\u04ff\u0370-\u03ff]{2,}", line)
                if len(words) >= 25:
                    violations.append(f"{label}:{i}: [possible_corpus_text] line has {len(words)} words ({len(line)} chars)")
                    break


def scan_pdf(label: str, data: bytes, ctx: ScanContext, violations: list):
    for m in PDF_META_RE.finditer(data):
        key = m.group(1).decode("latin-1")
        val = m.group(2).decode("latin-1", errors="replace").strip()
        if val:
            val_low = val.lower()
            if key in ("Author", "Creator", "Producer") and any(p.search(val_low) for _, p, _, _ in ctx.all_patterns):
                violations.append(f"{label}: [pdf_metadata] /{key} contains identifying text <REDACTED>")
            elif key == "Author":
                violations.append(f"{label}: [pdf_metadata] non-empty /Author")
            elif key in ("Creator", "Producer") and re.search(r"matplotlib|home|users|python", val, re.I):
                violations.append(f"{label}: [pdf_metadata] non-empty /{key} {val!r}")
    for m in PDF_META_HEX_RE.finditer(data):
        key = m.group(1).decode("latin-1")
        val = decode_pdf_hex(m.group(2)).strip()
        if val:
            if key == "Author":
                violations.append(f"{label}: [pdf_metadata] non-empty /Author")
            scan_text(f"{label}[/{key}]", val, ctx, violations)
    scan_text(f"{label}[raw]", data.decode("latin-1", errors="replace"), ctx, violations)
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
        scan_text(f"{label}[stream{stream_idx}]", dec.decode("latin-1", errors="replace"), ctx, violations)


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


def scan_bytes(rel_path: str, data: bytes, ctx: ScanContext, violations: list):
    base = os.path.basename(rel_path)
    low = base.lower()
    if low.endswith(".gz") and not low.endswith(".tar.gz"):
        if len(data) >= 10 and data[:2] == b"\x1f\x8b":
            flg = data[3]
            mtime = struct.unpack("<I", data[4:8])[0]
            if flg & 0x08:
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
        scan_text(f"{rel_path}[gunzip]", inner.decode("utf-8", errors="replace"), ctx, violations, is_data=inner_ext in (".csv", ".tsv", ".json"))
    elif low.endswith(".pdf"):
        scan_pdf(rel_path, data, ctx, violations)
    elif low.endswith(".png"):
        scan_png(rel_path, data, violations)
    else:
        ext = pathlib.Path(rel_path).suffix.lower()
        if ext in ALLOWED_TEXT_EXTS:
            text = data.decode("utf-8", errors="replace")
            is_data = ext in (".csv", ".tsv", ".json")
            scan_text(rel_path, text, ctx, violations, is_data=is_data)
        else:
            violations.append(f"{rel_path}: [unexpected_ext] unexpected file extension {ext!r}")


def check_dir(pkg_dir: pathlib.Path, max_bytes: int, ctx: ScanContext) -> tuple[int, int, list]:
    violations = []
    total_bytes = 0
    files_scanned = 0
    for root, dirs, files in os.walk(pkg_dir):
        for d in list(dirs):
            rel = os.path.relpath(os.path.join(root, d), pkg_dir)
            if FORBIDDEN_FILENAMES.search(d):
                violations.append(f"{rel}/: [forbidden_dir] disallowed directory name")
            scan_text(f"dirname:{rel}", rel, ctx, violations)
        for fn in sorted(files):
            full = pathlib.Path(root) / fn
            rel = os.path.relpath(full, pkg_dir)
            if full.is_symlink():
                violations.append(f"{rel}: [symlink] symlinks are not allowed")
                continue
            if FORBIDDEN_FILENAMES.search(fn):
                violations.append(f"{rel}: [forbidden_file] disallowed filename")
            scan_text(f"filename:{rel}", rel, ctx, violations)
            data = full.read_bytes()
            total_bytes += len(data)
            files_scanned += 1
            scan_bytes(rel, data, ctx, violations)
    if total_bytes > max_bytes:
        violations.append(f"<package>: [size_limit] unpacked size {total_bytes / (1024*1024):.2f} MiB exceeds {max_bytes / (1024*1024):.2f} MiB")
    return files_scanned, total_bytes, violations


def check_archive(archive_path: pathlib.Path, max_bytes: int, ctx: ScanContext) -> tuple[int, int, list]:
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
            scan_text(f"archive_name:{member.name}", member.name, ctx, violations)
            base = os.path.basename(member.name.rstrip("/"))
            if base and FORBIDDEN_FILENAMES.search(base):
                violations.append(f"archive:{member.name}: [forbidden_file] disallowed entry in archive")
            if member.isfile():
                count += 1
                f = tf.extractfile(member)
                if f is not None:
                    scan_bytes(f"archive:{member.name}", f.read(), ctx, violations)
    return count, len(raw), violations


def _make_png_with_text(text: bytes) -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"tEXt", text) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def run_selftest(repo: pathlib.Path) -> int:
    synth_host = "synth-build-host"
    ctx = ScanContext(repo, extra_hostnames=(synth_host,))
    assert ctx.commit_prefixes, f"No git commits loaded from {repo}"
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    raw_log = subprocess.run(["git", "-C", str(repo), "log", "--all", "--format=%an\t%ae"], capture_output=True, text=True, check=True).stdout.splitlines()
    # Pick a surname/name token and email dynamically without ever printing them.
    lat_word = next(
        p for ln in raw_log for p in re.split(r"[^A-Za-z]+", ln.split("\t")[0])
        if len(p) >= 5 and p.lower() not in GENERIC_IDENTITY_WORDS
    )
    lat_email = next(ln.split("\t")[1].strip() for ln in raw_log if "@" in ln and "noreply" not in ln.lower())
    cyr_word = next(iter(sorted(translit_variants(lat_word))), "")

    failures = []
    cases = []

    def expect_caught(case_name: str, expected_tag: str, fn):
        vs = fn()
        hit = any(f"[{expected_tag}]" in v for v in vs)
        cases.append((case_name, expected_tag, hit, vs))
        if not hit:
            failures.append(f"MISSED {case_name} (expected [{expected_tag}], got {vs})")
        else:
            sample = next(v for v in vs if f"[{expected_tag}]" in v)
            print(f"  OK [{case_name}] -> {sample}")

    with tempfile.TemporaryDirectory(prefix="anon_selftest_") as td:
        root = pathlib.Path(td)

        # 1. Own commit hash prefixes (8-char and 12-char)
        for length in (8, 12):
            def _run_hash(n=length):
                d = root / f"c_hash_{n}"
                d.mkdir()
                (d / "note.json").write_text(f'{{"ref": "{head[:n]}"}}\n', encoding="utf-8")
                return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
            expect_caught(f"own_commit_hash_{length}", "own_commit_hash", _run_hash)

        # 2. Control: pure numeric token and non-repo HF revision must NOT trigger own_commit_hash
        ctrl = root / "c_ctrl"
        ctrl.mkdir()
        (ctrl / "meta.json").write_text('{"n": 30534338, "rev": "deadbeef1234567890abcdef1234567890abcdef"}\n', encoding="utf-8")
        vs_ctrl = check_dir(ctrl, DEFAULT_MAX_BYTES, ctx)[2]
        if vs_ctrl:
            failures.append(f"FALSE POSITIVE on control tokens: {vs_ctrl}")
        else:
            print("  OK [negative_control_numeric_and_nonrepo_hash] -> 0 violations")

        # 3. Author name & email (Latin, redacted)
        def _run_lat():
            d = root / "c_lat"
            d.mkdir()
            (d / "a.txt").write_text(f"by {lat_word}\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("author_latin_name", "personal_identity_lat", _run_lat)

        def _run_email():
            d = root / "c_email"
            d.mkdir()
            (d / "a.txt").write_text(f"contact {lat_email}\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("author_email", "personal_email", _run_email)

        # 4. Author surname (Cyrillic transliteration, redacted)
        assert cyr_word, "Failed to generate Cyrillic transliteration for selftest"
        def _run_cyr():
            d = root / "c_cyr"
            d.mkdir()
            (d / "a.txt").write_text(f"автор {cyr_word}\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("author_cyrillic_name", "personal_identity_cyr", _run_cyr)

        # 5. University and department (EN + UK)
        for nm, txt in (
            ("university_en", "Igor Sikorsky Kyiv Polytechnic Institute\n"),
            ("department_uk", "Кафедра комп'ютерних наук\n"),
        ):
            def _run_u(n=nm, t=txt):
                d = root / f"c_{n}"
                d.mkdir()
                (d / "a.md").write_text(t, encoding="utf-8")
                return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
            expect_caught(nm, "university_or_dept", _run_u)

        # 6. Machine / host names
        for nm, txt in (("machine_rpi4", "run on rpi4\n"), ("machine_l4", "box tenzo-l4\n")):
            def _run_m(n=nm, t=txt):
                d = root / f"c_{n}"
                d.mkdir()
                (d / "a.txt").write_text(t, encoding="utf-8")
                return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
            expect_caught(nm, "machine_name", _run_m)
        def _run_hn():
            d = root / "c_host"
            d.mkdir()
            (d / "a.txt").write_text(f"host={synth_host}\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("local_hostname", "local_hostname", _run_hn)

        # 7. Internal branch and dir names
        def _run_br():
            d = root / "c_br"
            d.mkdir()
            (d / "a.txt").write_text("from claude/2026-12-22-bits\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("internal_branch_ref", "git_branch_ref", _run_br)

        def _run_dir():
            d = root / "c_dir"
            (d / "bits_support").mkdir(parents=True)
            (d / "bits_support" / "a.txt").write_text("ok\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("internal_dir_name", "internal_dir_name", _run_dir)

        # 8. Local /home/... path
        def _run_home():
            d = root / "c_home"
            d.mkdir()
            (d / "a.txt").write_text("/home/alice/project\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("unix_home_path", "unix_home_path", _run_home)

        # 9. Forbidden .ids file
        def _run_ids():
            d = root / "c_ids"
            d.mkdir()
            (d / "ntrex_eng.ids").write_text("1 2 3\n", encoding="utf-8")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("forbidden_ids_file", "forbidden_file", _run_ids)

        # 10. PNG tEXt metadata chunk
        def _run_png():
            d = root / "c_png"
            d.mkdir()
            (d / "fig.png").write_bytes(_make_png_with_text(b"Software\x00matplotlib"))
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("png_metadata", "png_metadata", _run_png)

        # 11. PDF /Author metadata
        def _run_pdf():
            d = root / "c_pdf"
            d.mkdir()
            (d / "fig.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Author (Alice Example) >> endobj\n%%EOF\n")
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("pdf_metadata", "pdf_metadata", _run_pdf)

        # 12. Gzip header FNAME and non-zero mtime
        def _run_gz():
            d = root / "c_gz"
            d.mkdir()
            buf = io.BytesIO()
            with gzip.GzipFile(filename="secret_orig.csv", mode="wb", fileobj=buf, mtime=1700000000) as gz:
                gz.write(b"a,b\n1,2\n")
            (d / "windows.csv.gz").write_bytes(buf.getvalue())
            return check_dir(d, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("gzip_metadata", "gzip_metadata", _run_gz)

        # 13. Tar non-zero uid/uname/mtime
        def _run_tar():
            arch = root / "bad.tar.gz"
            buf = io.BytesIO()
            with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                    data = b"ok\n"
                    ti = tarfile.TarInfo(name="a.txt")
                    ti.size = len(data)
                    ti.uid = 1000
                    ti.gid = 1000
                    ti.uname = "alice"
                    ti.mtime = 1700000000
                    tf.addfile(ti, io.BytesIO(data))
            arch.write_bytes(buf.getvalue())
            return check_archive(arch, DEFAULT_MAX_BYTES, ctx)[2]
        expect_caught("tar_metadata", "tar_metadata", _run_tar)

        # 14. Size limit (> max_bytes)
        def _run_sz():
            d = root / "c_sz"
            d.mkdir()
            (d / "big.txt").write_bytes(b"0" * 4096)
            return check_dir(d, 1024, ctx)[2]
        expect_caught("size_limit", "size_limit", _run_sz)

    if failures:
        print(f"SELFTEST FAIL: {len(failures)} issue(s)")
        for f in failures:
            print(" ", f)
        return 1
    print(f"SELFTEST PASS: {len(cases)}/{len(cases)} intentional violation classes caught; 0 false positives on control tokens")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package_dir", type=pathlib.Path, nargs="?")
    ap.add_argument("--archive", type=pathlib.Path)
    ap.add_argument("--repo", type=pathlib.Path, default=DEFAULT_REPO)
    ap.add_argument("--extra-hostname", action="append", default=[], help="Additional hostname(s) to reject (repeatable)")
    ap.add_argument("--max-mb", type=float, default=50.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return run_selftest(a.repo)
    if a.package_dir is None:
        ap.error("package_dir is required unless --selftest is given")
    max_bytes = int(a.max_mb * 1024 * 1024)
    if not a.package_dir.is_dir():
        print(f"ERROR: directory does not exist: {a.package_dir}", file=sys.stderr)
        return 2
    ctx = ScanContext(a.repo, extra_hostnames=tuple(a.extra_hostname))
    n_files, n_bytes, v_dir = check_dir(a.package_dir, max_bytes, ctx)
    violations = list(v_dir)
    print(f"DIR_FILES_SCANNED: {n_files}")
    print(f"UNPACKED_MB: {n_bytes / (1024 * 1024):.2f} MiB ({n_bytes} bytes)")
    if a.archive is not None:
        a_files, a_bytes, v_arch = check_archive(a.archive, max_bytes, ctx)
        violations.extend(v_arch)
        print(f"ARCHIVE_FILES_SCANNED: {a_files}")
        print(f"ARCHIVE_MB: {a_bytes / (1024 * 1024):.2f} MiB ({a_bytes} bytes)")
    print(f"VIOLATIONS: {len(violations)}")
    for v in violations:
        print("  FAIL:", v)
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
