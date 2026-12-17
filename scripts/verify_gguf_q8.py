#!/usr/bin/env python3
"""Verify BitNet Q8_0 token-embedding GGUF requantization against the original I2_S GGUF.

Uses GGUF type definitions from llama.cpp's gguf-py (gguf/constants.py) and
handles BitNet custom GGML_TYPE_I2_S (36) / GGML_TYPE_TL1 (38) tensor sizing.
Checks that:
1. Both GGUF files are structurally valid (data_start + last_offset + last_nbytes == file_size).
2. Tensor sets and shapes match exactly (except token_embd.weight dtype F16 -> Q8_0).
3. token_embd.weight has Q8_0 size = (n_elements // 32) * 34 bytes.
4. Every tensor other than token_embd.weight has identical dtype, shape, n_bytes, and raw SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

I2_S_DTYPE_ID = 36
TL1_DTYPE_ID = 38
TENZO_INT8_BYTES_PER_TOK = 851_620_864

SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def load_gguf_constants(gguf_py_dir: Path) -> tuple[dict[int, str], dict[int, tuple[int, int]], dict[str, int]]:
    const_path = gguf_py_dir / "gguf" / "constants.py"
    spec = importlib.util.spec_from_file_location("bitnet_gguf_constants", str(const_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load gguf constants from {const_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    type_names = {int(t.value): t.name for t in mod.GGMLQuantizationType}
    type_names.update({I2_S_DTYPE_ID: "I2_S", TL1_DTYPE_ID: "TL1", 39: "TL2"})
    quant_sizes = {int(k.value): tuple(v) for k, v in mod.GGML_QUANT_SIZES.items()}
    name_to_id = {v: k for k, v in type_names.items()}
    return type_names, quant_sizes, name_to_id


def _read_str(f: Any) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_kv_val(f: Any, vtype: int) -> None:
    if vtype == 8:
        _read_str(f)
    elif vtype == 9:
        elem_type, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n):
            _skip_kv_val(f, elem_type)
    elif vtype in SCALAR_FMT:
        f.read(struct.calcsize(SCALAR_FMT[vtype]))
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def compute_nbytes(
    dtype_id: int,
    n_elements: int,
    dims: tuple[int, ...],
    quant_sizes: dict[int, tuple[int, int]],
) -> int:
    if dtype_id in (I2_S_DTYPE_ID, TL1_DTYPE_ID):
        return n_elements // 4 + 32
    if dtype_id == 39:  # TL2
        nb = (dims[0] - 256) * dims[1] // 3 * 5 // 8 + 256 * dims[1] // 2 * 4 // 8
        if nb % 32 != 0:
            nb += 32 - (nb % 32)
        return nb
    if dtype_id not in quant_sizes:
        raise KeyError(f"Unknown GGML dtype_id={dtype_id}")
    block_size, type_size = quant_sizes[dtype_id]
    if n_elements % block_size != 0:
        raise ValueError(f"n_elements={n_elements} not divisible by block_size={block_size} for dtype={dtype_id}")
    return (n_elements // block_size) * type_size


def parse_gguf(
    path: Path,
    type_names: dict[int, str],
    quant_sizes: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype in SCALAR_FMT:
                alignment = int(struct.unpack(SCALAR_FMT[vtype], f.read(struct.calcsize(SCALAR_FMT[vtype])))[0])
            else:
                _skip_kv_val(f, vtype)

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            dtype_id, rel_offset = struct.unpack("<IQ", f.read(12))
            n_elements = 1
            for d in dims:
                n_elements *= d
            n_bytes = compute_nbytes(dtype_id, n_elements, dims, quant_sizes)
            tensors.append(
                {
                    "name": name,
                    "dtype_id": dtype_id,
                    "dtype": type_names.get(dtype_id, f"UNKNOWN_{dtype_id}"),
                    "dims": list(dims),
                    "n_elements": n_elements,
                    "n_bytes": n_bytes,
                    "rel_offset": rel_offset,
                }
            )
        header_end = f.tell()
        data_start = ((header_end + alignment - 1) // alignment) * alignment

    max_end = max((data_start + t["rel_offset"] + t["n_bytes"] for t in tensors), default=data_start)
    if max_end != file_size:
        raise ValueError(f"{path.name}: tensor data end {max_end} != file_size {file_size}")

    by_type: dict[str, dict[str, int]] = {}
    for t in tensors:
        entry = by_type.setdefault(t["dtype"], {"count": 0, "n_bytes": 0})
        entry["count"] += 1
        entry["n_bytes"] += t["n_bytes"]

    return {
        "file": path.name,
        "file_size": file_size,
        "version": version,
        "alignment": alignment,
        "data_start": data_start,
        "n_tensors": len(tensors),
        "total_tensor_bytes": sum(t["n_bytes"] for t in tensors),
        "by_type": by_type,
        "tensors": tensors,
    }


def sha256_slice(path: Path, start: int, length: int, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    rem = length
    with path.open("rb") as f:
        f.seek(start)
        while rem > 0:
            buf = f.read(min(chunk_size, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF reading {path.name} at offset {f.tell()}")
            h.update(buf)
            rem -= len(buf)
    return h.hexdigest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify GGUF Q8_0 token_embd parity against original I2_S GGUF.")
    ap.add_argument("--orig", required=True, help="Path to original ggml-model-i2_s.gguf")
    ap.add_argument("--new", default=None, help="Path to new ggml-model-i2_s-embq8.gguf")
    ap.add_argument("--gguf-py", required=True, help="Path to llama.cpp/gguf-py directory")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--check-orig-only", action="store_true")
    args = ap.parse_args()

    type_names, quant_sizes, _ = load_gguf_constants(Path(args.gguf_py))
    orig_path = Path(args.orig)
    orig_info = parse_gguf(orig_path, type_names, quant_sizes)

    if args.check_orig_only:
        summary = {
            "status": "ORIG_OK",
            "file": orig_info["file"],
            "n_tensors": orig_info["n_tensors"],
            "total_tensor_bytes": orig_info["total_tensor_bytes"],
            "by_type": orig_info["by_type"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not args.new:
        raise ValueError("--new is required unless --check-orig-only is set")
    new_path = Path(args.new)
    new_info = parse_gguf(new_path, type_names, quant_sizes)

    orig_map = {t["name"]: t for t in orig_info["tensors"]}
    new_map = {t["name"]: t for t in new_info["tensors"]}

    mismatches: list[str] = []
    if set(orig_map) != set(new_map):
        missing = sorted(set(orig_map) - set(new_map))
        extra = sorted(set(new_map) - set(orig_map))
        mismatches.append(f"tensor set differs: missing={missing[:5]}, extra={extra[:5]}")

    identical_non_emb_count = 0
    emb_orig = orig_map.get("token_embd.weight")
    emb_new = new_map.get("token_embd.weight")
    if emb_orig is None or emb_new is None:
        mismatches.append("missing token_embd.weight")
    else:
        if emb_orig["dtype"] != "F16":
            mismatches.append(f"orig token_embd.weight dtype={emb_orig['dtype']}, expected F16")
        if emb_new["dtype"] != "Q8_0":
            mismatches.append(f"new token_embd.weight dtype={emb_new['dtype']}, expected Q8_0")
        if emb_orig["dims"] != emb_new["dims"] or emb_orig["n_elements"] != emb_new["n_elements"]:
            mismatches.append(f"token_embd.weight shape mismatch: {emb_orig['dims']} vs {emb_new['dims']}")
        expected_q8_bytes = (emb_new["n_elements"] // 32) * 34
        if emb_new["n_bytes"] != expected_q8_bytes:
            mismatches.append(
                f"token_embd.weight Q8_0 bytes={emb_new['n_bytes']} != expected {expected_q8_bytes}"
            )

    for name in sorted(set(orig_map) & set(new_map)):
        if name == "token_embd.weight":
            continue
        to = orig_map[name]
        tn = new_map[name]
        if to["dtype_id"] != tn["dtype_id"] or to["dims"] != tn["dims"] or to["n_bytes"] != tn["n_bytes"]:
            mismatches.append(
                f"{name}: metadata mismatch orig=({to['dtype']},{to['dims']},{to['n_bytes']}) "
                f"vs new=({tn['dtype']},{tn['dims']},{tn['n_bytes']})"
            )
            continue
        ho = sha256_slice(orig_path, orig_info["data_start"] + to["rel_offset"], to["n_bytes"])
        hn = sha256_slice(new_path, new_info["data_start"] + tn["rel_offset"], tn["n_bytes"])
        if ho != hn:
            mismatches.append(f"{name}: raw byte SHA-256 mismatch ({ho[:12]} vs {hn[:12]})")
        else:
            identical_non_emb_count += 1

    passed = len(mismatches) == 0 and identical_non_emb_count == (orig_info["n_tensors"] - 1)
    new_file_sha = sha256_file(new_path) if passed else ""
    total_new_bytes = new_info["total_tensor_bytes"]
    total_orig_bytes = orig_info["total_tensor_bytes"]

    report: dict[str, Any] = {
        "pass": passed,
        "mismatches": mismatches,
        "identical_non_embedding_tensors": identical_non_emb_count,
        "expected_non_embedding_tensors": orig_info["n_tensors"] - 1,
        "orig": {
            "file": orig_info["file"],
            "file_size": orig_info["file_size"],
            "n_tensors": orig_info["n_tensors"],
            "total_tensor_bytes": total_orig_bytes,
            "by_type": orig_info["by_type"],
            "token_embd": emb_orig,
        },
        "new": {
            "file": new_info["file"],
            "file_size": new_info["file_size"],
            "sha256": new_file_sha,
            "n_tensors": new_info["n_tensors"],
            "total_tensor_bytes": total_new_bytes,
            "by_type": new_info["by_type"],
            "token_embd": emb_new,
        },
        "bytes_attribution": {
            "tenzo_int8_bytes": TENZO_INT8_BYTES_PER_TOK,
            "bitnet_f16_bytes": total_orig_bytes,
            "bitnet_q8_bytes": total_new_bytes,
            "bitnet_q8_over_tenzo": total_new_bytes / TENZO_INT8_BYTES_PER_TOK,
            "bitnet_f16_over_bitnet_q8": total_orig_bytes / total_new_bytes,
        },
    }

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.out_md:
        p = Path(args.out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# `B2-q8` GGUF Tensor Verification",
            "",
            f"- **Verdict:** **{'PASS' if passed else 'FAIL'}**",
            f"- **Identical non-embedding tensors:** `{identical_non_emb_count}/{orig_info['n_tensors'] - 1}` (byte-for-byte SHA-256 + dtype + shape)",
            f"- **Original `token_embd.weight` (`{orig_info['file']}`):** `{emb_orig['dtype'] if emb_orig else 'missing'}`, `{emb_orig['n_bytes'] if emb_orig else 0:,} B`",
            f"- **New `token_embd.weight` (`{new_info['file']}`):** `{emb_new['dtype'] if emb_new else 'missing'}`, `{emb_new['n_bytes'] if emb_new else 0:,} B` (`{emb_new['n_bytes'] / 1e6 if emb_new else 0:.2f} MB`)",
            f"- **Total tensor bytes (`bitnet.cpp` Q8_0 emb):** `{total_new_bytes:,} B` (`{total_new_bytes / 1e9:.4f} GB/tok`) vs Tenzo `int8_fused` `{TENZO_INT8_BYTES_PER_TOK:,} B` (`{TENZO_INT8_BYTES_PER_TOK / 1e9:.4f} GB/tok`)",
            f"- **Predicted bytes ratio (`bitnet-q8 / Tenzo`):** **`{total_new_bytes / TENZO_INT8_BYTES_PER_TOK:.4f}×`** (`bitnet-f16 / bitnet-q8 = {total_orig_bytes / total_new_bytes:.4f}×`)",
            f"- **`{new_info['file']}` SHA-256:** `{new_file_sha}`",
        ]
        if mismatches:
            lines += ["", "## Mismatches", ""] + [f"- `{m}`" for m in mismatches]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"verify_gguf_q8: pass={passed} identical_non_emb={identical_non_emb_count}/{orig_info['n_tensors'] - 1} total_new_bytes={total_new_bytes}")
    if mismatches:
        for m in mismatches:
            print(f"MISMATCH: {m}", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
