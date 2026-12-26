#!/usr/bin/env python3
"""Read-only test for the release v7 specification (Pool A filter, new manifests, licences, expected numbers draft).

Run: python3 results/2026-12-25_ds/repro/test_release_v7_pool_a.py
No files in release/ or paper/ are modified; reads via `git show` only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = "6b384dbf"
OLD_REF = "1370bd02"
SPEC = HERE / "RELEASE_V7_SPEC.md"
MANIFEST = HERE / "release_v7_manifest.json"
DRAFT = HERE / "expected_numbers_v7_additions.json"
EXPECTED_19 = [
    "eurollm-1.7b", "falcon3-3b-base", "gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-12b-pt",
    "gemma-3-4b-it", "gemma-3-4b-pt", "granite-3.3-2b-base", "llama-3.1-8b", "llama-3.2-1b",
    "llama-3.2-3b", "mistral-7b-v0.1", "olmo-2-0425-1b", "phi-4-mini-instruct", "qwen3-1.7b-base",
    "qwen3-14b-base", "salamandra-2b", "smollm3-3b-base", "tinyllama-1.1b-intermediate-step-1431k-3t",
]
EXCLUDES = ["llama-2-7b-hf", "occiglot-7b-de-en", "qwen3-8b-base", "qra-7b", "leo-hessianai-7b", "bggpt-7b-instruct-v0.2"]
CHECKS = []


def git_out(*a: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True)


def rec(name: str, cond: bool, info="") -> bool:
    CHECKS.append((name, bool(cond), info))
    print(f"test {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
    return bool(cond)


def norm(repo: str) -> str:
    return repo.split("/")[-1].lower().replace("meta-", "")


def keep_gguf(fn): return fn == "meta.json" or (fn.startswith("ntrexgguf_") and fn.endswith(".csv"))
def keep_wq(fn): return fn == "meta.json" or (fn.startswith("ntrexwq_") and fn.endswith(".csv"))
def keep_support(fn): return fn in ("windows.csv", "tokens_summary.csv", "meta.json", "lstar.json")


def test_manifest():
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rec("manifest_ref", man["bits_commit"].startswith(REF), man["bits_commit"])
    dirs = man["directories"]
    rec("manifest_dirs", set(dirs) == {"weights/gguf_da12", "weights/wq_da13", "cache/support"}, sorted(dirs))
    expected_counts = {"weights/gguf_da12": (42, 42), "weights/wq_da13": (31, 29), "cache/support": (74, 10)}
    filters = {"weights/gguf_da12": keep_gguf, "weights/wq_da13": keep_wq, "cache/support": keep_support}
    for name, d in dirs.items():
        all_ok = True
        info = ""
        for r in d["files"]:
            try:
                raw = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{r['src']}"])
            except subprocess.CalledProcessError as e:
                all_ok = False; info = f"missing {r['src']}"; break
            if len(raw) != r["bytes"] or hashlib.sha256(raw).hexdigest() != r["sha256"]:
                all_ok = False; info = f"hash/size mismatch {r['src']}"; break
            fn = r["src"].rsplit("/", 1)[-1]
            if bool(r["exported"]) != bool(filters[name](fn)):
                all_ok = False; info = f"exported filter mismatch {r['src']}"; break
            if r["exported"]:
                if name == "weights/gguf_da12":
                    exp = "weights/gguf_da12/" + r["src"].split("/gguf_da12/", 1)[1]
                elif name == "weights/wq_da13":
                    exp = "weights/wq_da13/" + r["src"].split("/wq_da13/", 1)[1]
                else:
                    exp = "cache/support/" + r["src"].split("/data/", 1)[1]
                if r.get("dst") != exp:
                    all_ok = False; info = f"dst mismatch {r['src']}"; break
        rec(f"manifest_{name.replace('/', '_')}_integrity", all_ok, info)
        exp_all, exp_export = expected_counts[name]
        rec(f"manifest_{name.replace('/', '_')}_counts",
            d["total_count"] == exp_all and d["exported_count"] == exp_export
            and len(d["files"]) == exp_all and sum(r["exported"] for r in d["files"]) == exp_export,
            (d["total_count"], d["exported_count"]))
    # all source paths must belong to the declared src roots
    rec("manifest_sources_root", all(
        r["src"].startswith(dirs[k]["src"] + "/") for k, d in dirs.items() for r in d["files"]))
    # meta_bul files present in source list but not exported
    mb = [r for r in dirs["weights/wq_da13"]["files"] if r["src"].endswith("meta_bul.json")]
    rec("manifest_meta_bul_not_exported", len(mb) == 2 and all(not r["exported"] for r in mb), len(mb))
    rec("manifest_totals", man["totals"]["files_all"] == 147 and man["totals"]["files_exported"] == 81
        and man["totals"]["exported_bytes"] == sum(d["exported_bytes"] for d in dirs.values()),
        man["totals"])


def load_candidates(ref: str) -> dict[str, set]:
    out: dict[str, set] = {}
    for path in ("results/2026-12-22_support/data", "results/2026-12-22_bits/data"):
        for f in git_out("ls-tree", "-r", "--name-only", ref, path).splitlines():
            if not f.endswith("/meta.json"):
                continue
            try:
                m = json.loads(git_out("show", f"{ref}:{f}"))
            except subprocess.CalledProcessError:
                continue
            repo = m.get("repo", "")
            if repo:
                out.setdefault(norm(repo), set()).add(m.get("family"))
    # pool_extra from colab branch (read-only); it contains no new keys beyond support/b1 but include to mirror sources.json
    try:
        for f in git_out("ls-tree", "-r", "--name-only", "origin/claude/2026-12-19-colab", "results/2026-12-22_bits_colab/bits").splitlines():
            if not f.endswith("/meta.json"):
                continue
            m = json.loads(git_out("show", f"origin/claude/2026-12-19-colab:{f}"))
            repo = m.get("repo", "")
            if repo:
                out.setdefault(norm(repo), set()).add(m.get("family"))
    except subprocess.CalledProcessError:
        pass
    return out


def test_pool_a():
    adapt_txt = git_out("show", f"{REF}:results/2026-12-22_support/ADAPT_PAIRS.csv")
    adapted = {norm(r["adapted_repo"]) for r in csv.DictReader(io.StringIO(adapt_txt))}
    cands = load_candidates(REF)
    pre = sorted(k for k, fams in cands.items()
                 if k not in adapted and not any(f == "Qwen2.5" for f in fams))
    post = [k for k in pre if k not in EXCLUDES]
    rec("pool_before_explicit_22", len(pre) == 22, len(pre))
    rec("pool_after_19", len(post) == 19 and sorted(post) == sorted(EXPECTED_19), (len(post), sorted(set(post) ^ set(EXPECTED_19))))
    rec("pool_explicit_excludes_cover_new",
        set(EXCLUDES) <= set(cands) and sorted(set(EXCLUDES) & set(pre)) == ["llama-2-7b-hf", "occiglot-7b-de-en", "qwen3-8b-base"]
        and sorted(set(EXCLUDES) - set(pre)) == ["bggpt-7b-instruct-v0.2", "leo-hessianai-7b", "qra-7b"],
        (sorted(set(EXCLUDES) & set(pre)), sorted(set(EXCLUDES) - set(pre))))
    rec("pool_three_non_adapted_new", sorted(set(pre) - set(post)) == ["llama-2-7b-hf", "occiglot-7b-de-en", "qwen3-8b-base"],
        sorted(set(pre) - set(post)))
    # baseline at old pin 1370bd02 gives exactly the same 19 models
    old_adapt = {norm(r["adapted_repo"]) for r in csv.DictReader(io.StringIO(
        git_out("show", f"{OLD_REF}:results/2026-12-22_support/ADAPT_PAIRS.csv")))}
    old_cands = load_candidates(OLD_REF)
    old_pool = sorted(k for k, fams in old_cands.items()
                      if k not in old_adapt and not any(f == "Qwen2.5" for f in fams)
                      and k not in EXCLUDES)
    rec("pool_baseline_1370_same_19", old_pool == sorted(EXPECTED_19) and len(old_pool) == 19,
        (len(old_pool), sorted(set(old_pool) ^ set(EXPECTED_19))))
    # without explicit excludes, would be 22 (20 if only Qwen3-8B excluded; 21 if only llama-2; etc.)
    rec("pool_without_exclude_is_22", len([k for k in pre if k not in adapted]) == 22, len(pre))
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rec("pool_manifest_lists_19", man["pool_a"]["count_before"] == 22 and man["pool_a"]["count_after"] == 19
        and sorted(man["pool_a"]["after_all_excludes"]) == sorted(EXPECTED_19))


def test_draft():
    d = json.loads(DRAFT.read_text(encoding="utf-8"))
    checks = d["checks"]
    ids = [c["id"] for c in checks]
    rec("draft_unique_ids", len(ids) == len(set(ids)) == 94, (len(ids), len(set(ids))))
    rec("draft_required_prefixes", all(any(x.startswith(p) for x in ids) for p in ("E7_", "E22_", "E23_", "E24_", "E25_", "E27_")))
    rec("draft_fields", all(all(k in c for k in ("id", "label", "path", "expected", "tol")) for c in checks))
    v6 = json.loads(git_out("show", "origin/agent2/2026-12-24-agy:release/expected_numbers.json"))
    v6_ids = {c["id"] for c in v6["checks"]}
    new_ids = {x for x in ids if not x.startswith("E7_")}
    rec("draft_new_ids_not_in_v6", not (new_ids & v6_ids), sorted(new_ids & v6_ids)[:5])
    rec("draft_E7_ids_replace_v6", {x for x in ids if x.startswith("E7_")} <= v6_ids)
    # verify selected expected values against closed JSON @6b384dbf
    ref = "6b384dbf"
    def J(f): return json.loads(git_out("show", f"{ref}:results/2026-12-22_support/{f}"))
    by_id = {c["id"]: c["expected"] for c in checks}
    d2 = J("d2_eleven.json")["eleven_pairs"]
    dc = J("da13_cache.json"); d14 = J("da14_control.json"); d12 = J("da12_q4km.json")
    ok = (abs(by_id["E7_nt"] - d2["did"]["point"]) <= 0.0005
          and abs(by_id["E22_c_nt"] - dc["ntrex | llama2"]["per_token"]["mean"]["point"]) <= 0.0005
          and abs(by_id["E23_own_nt"] - dc["ntrex | llama2"]["against_base"]["own_language_cheaper"]["point"]) <= 0.0005
          and abs(by_id["E24_n"] - d14["ntrex"]["polish_against_occiglot"]["mean"]["point"]) <= 0.0005
          and abs(by_id["E25_c_n_bp"] - dc["ntrex | mistral bul/pol"]["same_text"]["mean"]["point"]) <= 0.0005
          and abs(by_id["E27_4b"] - d12["pairs"]["4b"]["mean"]["point"]) <= 0.0005)
    rec("draft_key_values_vs_closed_json", ok)


def test_spec():
    s = SPEC.read_text(encoding="utf-8")
    must = ["6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0", "llama-2-7b-hf", "occiglot-7b-de-en", "qwen3-8b-base",
            "OPI-PG/Qra-7b", "llama2", "LeoLM/leo-hessianai-7b", "INSAIT-Institute/BgGPT-7B-Instruct-v0.2",
            "apache-2.0", "occiglot/occiglot-7b-de-en", "NousResearch/Llama-2-7b-hf",
            "https://www.statmt.org/wmt18/translation-task.html",
            "https://www.statmt.org/wmt20/translation-task.html",
            "https://www.statmt.org/wmt23/translation-task.html",
            "E22", "E23", "E24", "E25", "E27", "expected_numbers_v7_additions.json"]
    rec("spec_required_content", all(x in s for x in must), [x for x in must if x not in s])
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = []
    for _k, d in man["directories"].items():
        for r in d["files"]:
            needle = f"{r['src']} | {r.get('dst', '-')} | {r['bytes']} | {r['sha256']} | {'yes' if r['exported'] else 'no'}"
            if needle not in s:
                missing.append(r["src"]); break
    rec("spec_has_all_manifest_rows", not missing, missing)


def main() -> int:
    test_manifest()
    test_pool_a()
    test_draft()
    test_spec()
    ok = all(c[1] for c in CHECKS)
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in CHECKS)}/{len(CHECKS)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
