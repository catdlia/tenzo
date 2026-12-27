#!/usr/bin/env python3
"""D-A16 (core, 25 Dec): what the queue needs beside bits_da16.py. No code of the order is changed.
  da16_check.py prepared DATA OUT FW2      data summary for git: slice and document-list sha256, dedup log (no texts, no tokens)
  da16_check.py probe VERDICT.json         exit 0 main runs go, 3 the probe rule says stop, 1 the probe gates failed
  da16_check.py forecast TRAIN_LOG EL LIM T_MEASURE   exit 3 when the main runs and measurements do not fit into the limit
  da16_check.py eager META.json            exit 1 when the eager gate of a measurement is not met
  da16_check.py rate TRAIN_LOG             tokens/s of a training run (D-A16b, for cost-plan)
  da16_check.py decision COST.json         one word for the queue (full|noweights|nobg2|probeonly) and the forecasts
  da16_check.py selftest"""
import gzip
import hashlib
import json
import pathlib
import statistics
import sys

STEP_TOKENS = 64 * 2048
MAIN_TOKENS = 4 * 110_000_000      # UK-1, UK-2, BG-1, BG-2
UNITS = 150      # core 25 Dec 22:01 (110, then 130); lim holds the seconds of the same units at this card's price


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prepared(data, out, fw2):
    data, out = pathlib.Path(data), pathlib.Path(out)
    raw = (data / "meta.json").read_bytes()
    m = json.loads(raw)
    s = dict(fineweb2_revision=fw2, fineweb_edu_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", base=m["base"], ngram=m["ngram"],
             budgets=m["budgets"], slices=m["slices"], eng=m["eng"], disjoint_by_sha256=m["disjoint_by_sha256"],
             final_overlap_zero=m["final_overlap_zero"], dup_skipped=m["dup_skipped"], dedup=m["dedup"],
             docs_list_sha256={k: sha("\n".join(v).encode()) for k, v in m["docs"].items()},
             docs_sha256_json_sha256=sha((data / "docs_sha256.json").read_bytes()), meta_json_sha256=sha(raw))
    log = (data / "dedup_log.json").read_bytes()
    s["dedup_log_sha256"] = sha(log)
    s.update({k: m[k] for k in ("prior_docs_exact", "prior_docs_removed", "prior_dup_skipped", "first_base_docs") if k in m})      # second base
    out.mkdir(parents=True, exist_ok=True)
    big = len(log) > 4_000_000
    (out / ("dedup_log.json.gz" if big else "dedup_log.json")).write_bytes(gzip.compress(log, mtime=0) if big else log)
    (out / "prepare.json").write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n")
    print("DA16 data: " + ", ".join(f"{k} {v['tokens']} tok {v['n_docs']} docs" for k, v in m["slices"].items())
          + f"; final overlap zero: {m['final_overlap_zero']}", flush=True)
    return 0 if m["final_overlap_zero"] and m["disjoint_by_sha256"] else 1


REMOVED_PRIOR = {"UK-0": 1538, "UK-1": 2928, "UK-2": 3026, "BG-1": 700, "BG-2": 664}     # cloud_req_core_32: as on the first attempt


def gate(data):
    """cloud_req_core_32: ENG skips exactly one repeat of the first base's list and the other runs none; the 13-gram filter cuts as
    many first-base documents as before; every list is walked to its end; zero final overlap."""
    m = json.loads((pathlib.Path(data) / "meta.json").read_text())
    names, d, bad = [*REMOVED_PRIOR, "ENG"], m.get("dedup", {}), []
    if m.get("prior_dup_skipped") != {k: int(k == "ENG") for k in names}:
        bad.append(f"prior_dup_skipped {m.get('prior_dup_skipped')}")
    removed = {k: d.get(k, {}).get("prior_removed") for k in REMOVED_PRIOR}
    if removed != REMOVED_PRIOR:
        bad.append(f"removed_prior {removed}")
    walked = {k: (d.get(k, {}).get("prior_consumed_docs"), d.get(k, {}).get("prior_total_docs")) for k in names}
    if any(a is None or a != b for a, b in walked.values()):
        bad.append(f"prior lists walked {walked}")
    if m.get("final_overlap_zero") is not True:
        bad.append("final overlap is not zero")
    print("DA16 GATE " + ("FAIL: " + "; ".join(bad) if bad else f"ok (core_32), ENG removed_prior {d['ENG'].get('prior_removed')}"), flush=True)
    return 1 if bad else 0


def probe(path):
    r = json.loads(pathlib.Path(path).read_text())
    if not r["gates"]["passed"]:
        print("DA16PROBE gates FAIL: " + "; ".join(r["gates"]["reasons"])[:400])
        return 1
    print("DA16PROBE did " + ", ".join(f"{k} {v['point']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in r["did"].items())
          + f"; at {r['decision_at']}: {r['decision']}")
    if r["decision_at"] != "50M":
        return 1
    return 0 if r["decision"].startswith("основні") else 3


def speed(log):
    rows = [json.loads(l) for l in pathlib.Path(log).read_text().splitlines() if l.strip()]
    d = [b["seconds"] - a["seconds"] for a, b in zip(rows, rows[1:]) if b["step"] == a["step"] + 1 and b["seconds"] > a["seconds"]]
    return STEP_TOKENS / statistics.median(d)


def rate(log):
    print(f"{speed(log):.0f}")
    return 0


def decision(path):
    r = json.loads(pathlib.Path(path).read_text())
    d = r["decision"]
    words = {"повні прогони (з вагами)": "full", "вирізати ваги": "noweights",
             "вирізати ваги і BG-2 (розкид рецепта лише з UK)": "nobg2", "друга база: лише проба": "probeonly"}
    if d not in words:
        return 1
    f = ", ".join(f"{k} {v['units']} units {v['hours']} h" for k, v in r["forecasts"].items())
    print(f"{words[d]} ({d}; limit {r['limit_units']} units; {f})")
    return 0


def forecast(log, el, lim, t_measure):
    rate = speed(log)
    train = MAIN_TOKENS / rate
    # one probe measurement = 8 language corpora of the cache; a main model has 12 of the cache and 4 of the weights
    measure = 5 * t_measure * 16 / 8
    total = el + 1.1 * (train + measure)
    print(f"DA16FORECAST {rate:.0f} tok/s; main training {train:.0f} s, measurements {measure:.0f} s: whole order {total:.0f} s of {lim:.0f} "
          f"= {total * UNITS / lim:.1f} of {UNITS} units (spent {el * UNITS / lim:.1f})", flush=True)
    return 0 if total <= lim else 3


def eager(path):
    m = json.loads(pathlib.Path(path).read_text())
    ok = m["eager_max_abs_dlp"] < 1e-3 and m["n_eager_windows"] > 0
    print(f"DA16EAGER {m['run']} {m['stage']}: max |dlp| {m['eager_max_abs_dlp']:.2e} {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def selftest():
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "data").mkdir()
    meta = dict(base={}, ngram=13, budgets={}, slices={"UK-0": dict(tokens=5, n_docs=1)}, eng={}, disjoint_by_sha256=True, final_overlap_zero=True,
                dup_skipped=0, dedup={}, docs={"UK-0": ["a"]})
    (d / "data/meta.json").write_text(json.dumps(meta))
    (d / "data/docs_sha256.json").write_text(json.dumps(meta["docs"]))
    (d / "data/dedup_log.json").write_text("{}")
    assert prepared(d / "data", d / "out", "rev") == 0 and json.loads((d / "out/prepare.json").read_text())["docs_list_sha256"]["UK-0"] == sha(b"a")
    names = [*REMOVED_PRIOR, "ENG"]
    ok = dict(prior_dup_skipped={k: int(k == "ENG") for k in names}, final_overlap_zero=True,
              dedup={k: dict(prior_removed=REMOVED_PRIOR.get(k, 7), prior_consumed_docs=9, prior_total_docs=9) for k in names})
    cases = [({}, 0), (dict(final_overlap_zero=False), 1), (dict(prior_dup_skipped={k: 0 for k in names}), 1),
             (dict(dedup={**ok["dedup"], "UK-1": {**ok["dedup"]["UK-1"], "prior_removed": 2927}}), 1),
             (dict(dedup={**ok["dedup"], "ENG": {**ok["dedup"]["ENG"], "prior_consumed_docs": 8}}), 1)]
    for change, want in cases:
        (d / "data/meta.json").write_text(json.dumps({**meta, **ok, **change}))
        assert gate(d / "data") == want, change
    base = dict(gates=dict(passed=True, reasons=[]), did={"50M": dict(point=0.2, lo=0.1, hi=0.3)}, decision_at="50M", decision="основні прогони 100 млн")
    for change, want in ((dict(), 0), (dict(decision="стоп"), 3), (dict(gates=dict(passed=False, reasons=["x"])), 1), (dict(decision_at="25M"), 1)):
        (d / "v.json").write_text(json.dumps({**base, **change}))
        assert probe(d / "v.json") == want, change
    (d / "log").write_text("".join(json.dumps(dict(step=i, seconds=10.0 * i)) + "\n" for i in range(1, 6)))
    assert forecast(d / "log", 3000, 50000, 300) == 0 and forecast(d / "log", 3000, 41293, 300) == 3
    assert f"{speed(d / 'log'):.0f}" == "13107"
    for text, code in (("вирізати ваги", 0), ("щось інше", 1)):
        (d / "c.json").write_text(json.dumps(dict(decision=text, limit_units=199.7, forecasts=dict(full=dict(units=1.0, hours=0.1)))))
        assert decision(d / "c.json") == code
    (d / "m.json").write_text(json.dumps(dict(run="x", stage="cache", eager_max_abs_dlp=1e-2, n_eager_windows=2)))
    assert eager(d / "m.json") == 1
    print("DA16CHECK selftest PASS")
    return 0


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    sys.exit(prepared(*a) if c == "prepared" else gate(*a) if c == "gate" else probe(*a) if c == "probe" else eager(*a) if c == "eager"
             else forecast(a[0], float(a[1]), float(a[2]), float(a[3])) if c == "forecast" else rate(*a) if c == "rate"
             else decision(*a) if c == "decision" else selftest())
