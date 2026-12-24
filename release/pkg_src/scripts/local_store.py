"""Filesystem-only data loader for the anonymous reproduction package.

Reads plain CSV or deterministic gzip-compressed CSV (.csv.gz) files from
<package_root>/data/ with zero git and zero network calls.
"""
import csv
import gzip
import io
import json
import pathlib

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_ROOT = PKG_ROOT / "data"


def resolve(rel_path: str) -> pathlib.Path:
    """Return existing path for rel_path or rel_path + '.gz' under DATA_ROOT."""
    p = DATA_ROOT / rel_path
    if p.exists():
        return p
    pgz = DATA_ROOT / (rel_path + ".gz")
    if pgz.exists():
        return pgz
    raise FileNotFoundError(f"Missing bundled data file: {rel_path} (or .gz)")


def exists(rel_path: str) -> bool:
    return (DATA_ROOT / rel_path).exists() or (DATA_ROOT / (rel_path + ".gz")).exists()


def read_text(rel_path: str) -> str:
    p = resolve(rel_path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
            return f.read()
    return p.read_text(encoding="utf-8")


def read_json(rel_path: str):
    return json.loads(read_text(rel_path))


def read_csv_rows(rel_path: str) -> list:
    txt = read_text(rel_path)
    return list(csv.DictReader(io.StringIO(txt)))


def read_csv_rows_skip_comments(rel_path: str) -> tuple[list[str], list[dict]]:
    lines = read_text(rel_path).splitlines()
    comments = [ln[2:] for ln in lines if ln.startswith("#")]
    body = "\n".join(ln for ln in lines if not ln.startswith("#"))
    return comments, list(csv.DictReader(io.StringIO(body)))


def list_files(subdir: str) -> list[str]:
    """List logical relative paths (without trailing .gz) under DATA_ROOT/subdir."""
    base = DATA_ROOT / subdir
    if not base.is_dir():
        return []
    out = set()
    for p in base.rglob("*"):
        if p.is_file():
            rel = p.relative_to(DATA_ROOT).as_posix()
            if rel.endswith(".gz"):
                rel = rel[:-3]
            out.add(rel)
    return sorted(out)


def list_dirs_with(subdir: str, filename: str) -> list[str]:
    """List relative directory paths under subdir containing filename (or .gz)."""
    dirs = set()
    suffix = "/" + filename
    for rel in list_files(subdir):
        if rel.endswith(suffix) or rel == filename:
            dirs.add(rel.rsplit("/", 1)[0])
    return sorted(dirs)
