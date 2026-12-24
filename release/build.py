#!/usr/bin/env python3
"""Assemble the anonymous reviewer release package in one command.

Usage:
    python3 release/build.py --out DIR [--archive OUT.tar.gz] [--from-origin] [--no-gzip]

Reads pinned commits from release/sources.json (or current origin/* tips with
--from-origin), exports only per-window numeric sums and sanitized metadata,
copies self-contained Apache-2.0 scripts and docs from release/pkg_src/,
writes a deterministic anonymous .tar.gz if requested, and runs
release/check_anonymity.py on the result.
"""
import argparse
import csv
import gzip
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
PKG_SRC = HERE / "pkg_src"


def git_out(*args) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def git_bytes(*args) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout


def write_bytes(dst: pathlib.Path, data: bytes, compress_csv: bool):
    if compress_csv and dst.name == "windows.csv":
        dst = dst.with_name(dst.name + ".gz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
            gz.write(data)
        dst.write_bytes(buf.getvalue())
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)


def sanitize_json_obj(obj, drop_keys=()):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in drop_keys:
                continue
            out[k] = sanitize_json_obj(v, drop_keys)
        return out
    if isinstance(obj, list):
        return [sanitize_json_obj(x, drop_keys) for x in obj]
    return obj


STRIP_CSV_KEEP_COLS = {
    "ADAPT_PAIRS.csv": ("lang", "tier", "base_repo", "base_open_mirror", "adapted_repo", "adapted_revision", "license_adapted", "params_b"),
    "LANG_SUPPORT.csv": ("model", "hf_repo", "card_revision", "family", "list_type", "DE", "CS", "PL", "BG", "UK", "TR", "EL", "usable_D1"),
    "pairs.csv": ("base", "adapted", "lang", "other_languages_also_taught"),
}


def filter_csv_columns(raw: bytes, keep_cols: tuple[str, ...]) -> bytes:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(keep_cols), lineterminator="\n")
    writer.writeheader()
    for row in reader:
        writer.writerow({k: row.get(k, "") for k in keep_cols})
    return buf.getvalue().encode("utf-8")


def export_tree(ref: str, git_path: str, out_root: pathlib.Path, dest_prefix: str, compress_csv: bool, keep_fn):
    listing = git_out("ls-tree", "-r", "--name-only", ref, git_path).splitlines()
    count = 0
    for rel in listing:
        if not keep_fn(rel):
            continue
        sub = rel[len(git_path):].lstrip("/")
        dst = out_root / dest_prefix / sub if sub else out_root / dest_prefix / pathlib.Path(rel).name
        raw = git_bytes("show", f"{ref}:{rel}")
        fn = rel.rsplit("/", 1)[-1]
        if fn in STRIP_CSV_KEEP_COLS:
            raw = filter_csv_columns(raw, STRIP_CSV_KEEP_COLS[fn])
        elif rel.endswith("ids_meta.json"):
            obj = json.loads(raw.decode("utf-8"))
            # Retain only character counts; strip branch names and dataset hashes/notes.
            clean = {"chars": obj.get("chars", {})}
            raw = (json.dumps(clean, indent=1, sort_keys=True) + "\n").encode("utf-8")
        elif rel.endswith(".json"):
            obj = json.loads(raw.decode("utf-8"))
            clean = sanitize_json_obj(obj, drop_keys=("source", "dataset_slug", "work_dir", "host", "hostname"))
            raw = (json.dumps(clean, indent=1, sort_keys=True) + "\n").encode("utf-8")
        write_bytes(dst, raw, compress_csv)
        count += 1
    return count


def keep_support_data(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn in ("windows.csv", "tokens_summary.csv", "meta.json", "lstar.json")


def keep_gguf(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn == "meta.json" or (fn.startswith("ntrexgguf_") and fn.endswith(".csv"))


def keep_wq_siblings(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn == "meta.json" or (fn.startswith("ntrexwq_") and fn.endswith(".csv"))


def keep_colab_bits(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    if "/.rot" in rel or ".rot" in rel.rsplit("/", 2)[-2]:
        return fn in ("meta.json",) or (fn.endswith(".csv") and fn.count("_") == 1)
    return fn == "meta.json" or (fn.endswith(".csv") and fn.count("_") == 1)


def keep_core_3(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn == "meta.json" or (fn.startswith("ntrexwq_") and fn.endswith(".csv"))


def keep_fix_data(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn.endswith(".csv") and (fn.startswith("first_ntrex_") or fn.startswith("test_ntrex_") or fn.startswith("mix_ntrex_"))


def keep_fix_engine_kl(rel: str) -> bool:
    fn = rel.rsplit("/", 1)[-1]
    return fn.endswith("_ntrex.csv")


def build_tarball(src_dir: pathlib.Path, archive_path: pathlib.Path):
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for p in files:
                rel = p.relative_to(src_dir).as_posix()
                data = p.read_bytes()
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(data)
                ti.mode = 0o755 if p.suffix == ".py" else 0o644
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(data))
    archive_path.write_bytes(buf.getvalue())


def resolve_refs(cfg: dict, from_origin: bool) -> dict:
    if not from_origin:
        return dict(cfg["commits"])
    return {k: git_out("rev-parse", v).strip() for k, v in cfg["origin_branches"].items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--archive", type=pathlib.Path)
    ap.add_argument("--from-origin", action="store_true", help="Use current origin/* branch tips instead of pinned commits")
    ap.add_argument("--no-gzip", action="store_true", help="Leave windows.csv uncompressed")
    a = ap.parse_args()

    cfg = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    refs = resolve_refs(cfg, a.from_origin)
    compress_csv = not a.no_gzip

    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean package source files (scripts, docs, license, requirements)
    shutil.copytree(PKG_SRC, a.out, dirs_exist_ok=True)
    shutil.copy2(HERE / "expected_numbers.json", a.out / "expected_numbers.json")

    # Copy Apache-2.0 LICENSE from repository root
    shutil.copy2(REPO / "LICENSE", a.out / "LICENSE")

    # Copy sanitized QUANTIZER.md from bits_docs commit
    quant_md = git_bytes("show", f"{refs['bits_docs']}:results/2026-12-22_support/QUANTIZER.md")
    (a.out / "QUANTIZER.md").write_bytes(quant_md)

    # 2. Export only required per-window numeric sums and sanitized metadata
    data_dir = a.out / "data"
    specs = [
        (refs["bits"], "results/2026-12-22_support/data", "cache/support", keep_support_data),
        (refs["bits"], "results/2026-12-22_bits/data", "cache/b1", keep_support_data),
        (refs["bits"], "results/2026-12-22_support/gguf", "weights/gguf", keep_gguf),
        (refs["bits"], "results/2026-12-22_support/wq_siblings", "weights/siblings_sim", keep_wq_siblings),
        (refs["bits"], "results/2026-12-22_support/ids_meta.json", "meta", lambda r: True),
        (refs["bits"], "results/2026-12-22_support/p2_extra.csv", "meta", lambda r: True),
        (refs["bits"], "results/2026-12-22_support/pairs.csv", "meta", lambda r: True),
        (refs["bits"], "results/2026-12-22_support/ADAPT_PAIRS.csv", "meta", lambda r: True),
        (refs["bits"], "results/2026-12-22_support/LANG_SUPPORT.csv", "meta", lambda r: True),
        (refs["big"], "results/2026-12-23_big/data", "cache/large_models", keep_support_data),
        (refs["big"], "results/2026-12-23_big/data_9b", "cache/siblings_9b", keep_support_data),
        (refs["colab"], "results/2026-12-22_bits_colab/bits", "cache/pool_extra", keep_colab_bits),
        (refs["colab"], "results/2026-12-22_req/core_3", "weights/pool_sim", keep_core_3),
        (refs["long"], "results/2026-12-22_long/data/cure_qwen3-4b/scores.csv", "needle", lambda r: True),
        (refs["fix"], "results/2026-12-22_fix/engine/kl", "plans/engine_kl", keep_fix_engine_kl),
        (refs["fix"], "results/2026-12-22_fix/data", "plans/sim_data", keep_fix_data),
    ]
    total_files = 0
    for ref, gpath, dst_pref, fn in specs:
        n = export_tree(ref, gpath, data_dir, dst_pref, compress_csv, fn)
        total_files += n
    print(f"Exported {total_files} data files into {data_dir}")

    # 3. Record anonymous data manifest (no commit hashes, no branch names, no user info, no git URLs)
    manifest = {
        "schema_version": 1,
        "windows_csv_gzip": compress_csv,
        "data_files": total_files,
    }
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 4. Optional deterministic anonymous tarball
    cmd = [sys.executable, str(HERE / "check_anonymity.py"), str(a.out)]
    if a.archive is not None:
        build_tarball(a.out, a.archive)
        print(f"Wrote anonymous archive: {a.archive} ({a.archive.stat().st_size} bytes)")
        cmd.extend(["--archive", str(a.archive)])

    # 5. Mandatory anonymity, corpus-safety, metadata, and size verification
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print("ERROR: anonymity/size check failed", file=sys.stderr)
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
