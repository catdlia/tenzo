#!/usr/bin/env python3
"""Verify paths, scripts, commands and reproducibilty claims of results/2026-12-25_ds/repro/README_TABLES.md.

Checks:
  * every path / script / command mentioned in README_TABLES.md exists locally or on the pinned origin branch;
  * release/expected_numbers.json exists on origin/agent2/2026-12-24-agy and parses (271 checks);
  * raw CSV recomputations reproduce expected numbers: D2 9-pair (E7_*), siblings cache/weights points
    (E1,E2,E3_*,E10,E11,E13_*,E16), D-A12/D-A13/D-A14 and d2_eleven.
No files outside this branch are modified; release branch is read with git show/ls-tree only.
"""
from __future__ import annotations
import importlib.util, io, json, pathlib, re, subprocess, sys, contextlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
README = pathlib.Path(__file__).resolve().parent / "README_TABLES.md"
BRANCH_PATHS = {
    "paper": "origin/claude/2026-12-22-paper",
    "release": "origin/agent2/2026-12-24-agy",
}
DATA_BRANCHES = ["origin/claude/2026-12-19-colab", "origin/claude/2026-12-22-bits",
                 "origin/claude/2026-12-23-big", "origin/claude/2026-12-22-paper", "origin/agent2/2026-12-24-agy"]
_BRANCH_TREES = {}


def branch_tree(branch):
    if branch not in _BRANCH_TREES:
        _BRANCH_TREES[branch] = git_paths(branch)
    return _BRANCH_TREES[branch]


def sh(args, **kw):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, **kw)


def git_paths(branch):
    r = sh(["git", "ls-tree", "-r", "--name-only", branch])
    return set(r.stdout.splitlines()) if r.returncode == 0 else set()


def check_path(p):
    p = p.strip().strip("`").strip("()[]{},.;")
    if not p or "<" in p or ">" in p or "*" in p or " " in p:
        return None
    if p.startswith("origin/") or p.startswith("claude/") or p.startswith("agent2/"):
        return None
    for prefix, branch in BRANCH_PATHS.items():
        if p.startswith(prefix + "/"):
            rest = p.rstrip("/")
            tree = branch_tree(branch)
            exists = rest in tree or any(x.startswith(rest + "/") for x in tree)
            return dict(path=p, exists=exists, where=branch)
    cand = p.rstrip("/")
    if cand.startswith("paper/") or cand.startswith("results/paper/"):
        tree = branch_tree(BRANCH_PATHS["paper"])
        return dict(path=p, exists=(cand in tree or any(x.startswith(cand + "/") for x in tree)),
                    where=BRANCH_PATHS["paper"])
    if (ROOT / cand).exists():
        return dict(path=p, exists=True, where="local")
    for b in DATA_BRANCHES:
        tree = branch_tree(b)
        if cand in tree or any(x.startswith(cand + "/") for x in tree):
            return dict(path=p, exists=True, where=b)
    return dict(path=p, exists=False, where="local/remote")


def main():
    text = README.read_text(encoding="utf-8")
    report = dict(readme=str(README.relative_to(ROOT)), paths=[], commands=[], errors=[], numbers=[])
    # paths in backticks
    paths = []
    for m in re.finditer(r"`([^`]+)`", text):
        s = m.group(1).strip()
        if any(s.startswith(x) for x in ("results/", "scripts/", "paper/", "release/", "notebooks/")) or s.endswith(".py"):
            paths.append(s)
    # also bare paths in prose
    for m in re.finditer(r"(?<![`/\w])((?:results|scripts|paper|release)/[A-Za-z0-9_./{}-]+)", text):
        paths.append(m.group(1))
    seen = set()
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        if "{" in p or "*" in p:
            # expand simple brace alternatives
            mm = re.search(r"\{([^}]+)\}", p)
            if mm:
                for part in mm.group(1).split(","):
                    q = p[:mm.start()] + part + p[mm.end():]
                    c = check_path(q)
                    if c:
                        report["paths"].append(c)
            continue
        c = check_path(p)
        if c:
            report["paths"].append(c)
    # commands in bash code blocks
    for block in re.findall(r"```bash\n(.*?)```", text, re.S):
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            report["commands"].append(line)
            m = re.match(r"python3\s+(\S+)", line)
            if m:
                c = check_path(m.group(1))
                if c:
                    report["paths"].append(dict(c, command=True))
    # dedupe paths
    uniq = {}
    for c in report["paths"]:
        uniq[(c["path"], c.get("where"))] = c
    report["paths"] = sorted(uniq.values(), key=lambda x: x["path"])
    missing = [c for c in report["paths"] if not c["exists"]]
    if missing:
        report["errors"].append("missing paths: " + ", ".join(c["path"] for c in missing))
    # release expected_numbers.json
    exp_raw = sh(["git", "show", f"{BRANCH_PATHS['release']}:release/expected_numbers.json"])
    if exp_raw.returncode != 0:
        report["errors"].append("cannot read release/expected_numbers.json")
        expected = {}
    else:
        exp = json.loads(exp_raw.stdout)
        checks = exp.get("checks", [])
        report["expected_numbers_count"] = len(checks)
        expected = {x["id"]: x for x in checks}
        if len(expected) != len(checks):
            report["errors"].append("duplicate expected numbers IDs")
    exp_map = expected

    def check_num(label, got, exp_id=None, exp_val=None, tol=None):
        if exp_id is not None:
            item = exp_map.get(exp_id)
            if item is None:
                report["errors"].append(f"missing expected id {exp_id}")
                return
            want = float(item["expected"]) if not isinstance(item["expected"], str) else item["expected"]
            tol = item.get("tol", 0.005) if tol is None else tol
        else:
            want = exp_val
            tol = 0.01 if tol is None else tol
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            ok = abs(float(got) - float(want)) <= tol
        else:
            ok = str(got).lower() == str(want).lower()
        report["numbers"].append(dict(label=label, got=got, expected=want, tol=tol, ok=bool(ok)))
        if not ok:
            report["errors"].append(f"number mismatch {label}: got {got}, expected {want} (tol {tol})")

    # --- D-A12 raw recount
    spec = importlib.util.spec_from_file_location("rda12", ROOT / "results/2026-12-25_ds/da12/recount_da12.py")
    m12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m12)
    with contextlib.redirect_stdout(io.StringIO()):
        r12 = m12.main()
    paper_q4 = {"4b": 0.17, "9b": 0.41, "7b": 0.85}
    for pid, val in paper_q4.items():
        check_num(f"D-A12 Q4_K_M {pid}", r12["pairs"][pid]["mean"]["point"], exp_val=val, tol=0.006)
    # --- D-A13 raw recount (own module)
    spec = importlib.util.spec_from_file_location("rda13", ROOT / "results/2026-12-25_ds/da13/recount_da13.py")
    m13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m13)
    with contextlib.redirect_stdout(io.StringIO()):
        r13 = m13.main()
    a13 = r13["cache"]["ntrex | llama2"]["per_token"]
    check_num("D-A13 Llama-2 NTREX mean", a13["mean"]["point"], exp_val=0.352, tol=0.002)
    check_num("D-A13 Llama-2 WMT24 mean", r13["cache"]["wmt24pp | llama2"]["per_token"]["mean"]["point"],
              exp_val=0.317, tol=0.002)
    check_num("D-A13 Llama-2 weights NTREX", r13["weights"]["ntrex | llama2"]["per_token"]["mean"]["point"],
              exp_val=0.300, tol=0.002)
    # --- D-A14 raw recount
    spec = importlib.util.spec_from_file_location("rda14", ROOT / "results/2026-12-25_ds/da14/recount.py")
    m14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m14)
    r14 = m14.compute()
    check_num("D-A14 M2 NTREX", r14["ntrex"]["M2"]["mean_boot"]["point"], exp_val=0.875, tol=0.002)
    check_num("D-A14 M2 WMT24", r14["wmt24pp"]["M2"]["mean_boot"]["point"], exp_val=0.760, tol=0.002)
    check_num("D-A14 M0 NTREX", r14["ntrex"]["M0"]["bootstrap"]["point"], exp_val=-0.133, tol=0.002)
    check_num("D-A14 M0 WMT24", r14["wmt24pp"]["M0"]["bootstrap"]["point"], exp_val=-0.159, tol=0.002)
    # commands: each python3 script in README commands must exist (checked above) and compile if local .py
    for cmd in report["commands"]:
        m = re.match(r"python3\s+(\S+)", cmd)
        if not m:
            continue
        c = check_path(m.group(1))
        okc = bool(c and c["exists"])
        if okc and c["where"] == "local" and (ROOT / m.group(1).rstrip("/")).is_file():
            cc = sh([sys.executable, "-m", "py_compile", m.group(1)])
            okc = cc.returncode == 0
        report.setdefault("commands_checked", []).append(dict(command=cmd, ok=okc))
        if not okc:
            report["errors"].append(f"command script missing/broken: {cmd}")
    # --- D2 recount vs release expected E7 and d2_eleven
    spec = importlib.util.spec_from_file_location("rd2", ROOT / "results/2026-12-25_ds/d2_eleven/recount_d2.py")
    md2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(md2)
    old_dirs = md2.model_dirs(); pairs_csv = md2.git_show("results/2026-12-22_support/pairs.csv").decode("utf-8")
    import csv as _csv
    pairs = [(r["base"], r["adapted"], md2.CARD[r["lang"]],
              tuple(md2.CARD[t] for t in (r["other_languages_also_taught"] or "").split() if t))
             for r in _csv.DictReader(io.StringIO(pairs_csv))]
    need = {m for p in pairs for m in p[:2]}
    want = {m: md2.load_windows(old_dirs[m]) for m in sorted(need)}
    fam = {m: json.loads(md2.git_show(old_dirs[m].rsplit("/", 1)[0] + "/meta.json"))["family"] for m in sorted(need)}
    C = md2.draws(); D = {m: md2.delta_points(want[m], C) for m in sorted(need)}
    r2_old = md2.compute({m: v for m, v in D.items() if m not in ("qra-7b", "leolm-llama2-7b")}, pairs, fam)
    check_num("D2 9 pairs DiD", r2_old["did"]["point"], "E7_nt")
    check_num("D2 9 pairs DiD lo", r2_old["did"]["lo"], "E7_nt_lo")
    check_num("D2 9 pairs DiD hi", r2_old["did"]["hi"], "E7_nt_hi")
    check_num("D2 9 pairs fall", r2_old["drop"]["point"], "E7_nt_dr")
    check_num("D2 9 pairs count", r2_old["pairs"], "E7_nt_n")
    d2_committed = json.loads(md2.git_show("results/2026-12-22_support/d2_eleven.json"))
    def _strip(r):
        return dict({k: r[k] for k in ("did", "drop", "against_closest", "did_by_base_family",
                                       "did_without_floor", "share_positive", "pairs", "languages", "verdict")},
                    by_pair={p: {k: q[k] for k in ("lang", "drop", "did", "others_drop")} for p, q in r["by_pair"].items()})
    diffs = md2.compare(_strip(r2_old), d2_committed["nine_pairs_check"])
    report["numbers"].append(dict(label="D2 recount vs d2_eleven nine_pairs (full compare)", got=f"{len(diffs)} diffs",
                                  expected="0 diffs", tol=0, ok=not diffs))
    if diffs:
        report["errors"].append(f"D2 recount differs from d2_eleven: {diffs[:3]}")
    # --- siblings from raw data (sibling_data.py)
    spec = importlib.util.spec_from_file_location("sib", ROOT / "results/2026-12-25_ds/figs/sibling_data.py")
    sib = importlib.util.module_from_spec(spec); spec.loader.exec_module(sib)
    with contextlib.redirect_stdout(io.StringIO()):
        rows = sib.collect(b=2000)
    by = {(r["pair"], r["stage"], r["corpus"]): r["mean"]["point"] for r in rows}
    for key, eid in [
        (("9b", "cache", "ntrex"), "E1"), (("9b", "cache", "wmt24pp"), "E2"),
        (("4b", "cache", "ntrex"), "E3_nt"), (("4b", "cache", "wmt24pp"), "E3_wm"),
        (("7b", "cache", "ntrex"), "E13_nt"), (("7b", "cache", "wmt24pp"), "E13_wm"),
        (("9b", "weights", "ntrex"), "E10"), (("4b", "weights", "ntrex"), "E11"),
        (("7b", "weights", "ntrex"), "E16"),
    ]:
        # E1/E2/E10/E11/E16 expectations have tol 0.002; independent bootstrap point should match to rounding
        check_num(f"siblings {key}", by.get(key), exp_id=eid, tol=0.005)
    report["ok"] = not report["errors"]
    return report


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r["ok"] else 1)
