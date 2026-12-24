"""Which bits for which layer: a plan of the KV cache for one model, chosen on your texts, and a forecast whether a plan is worth it at all.

    python -m tenzo.kv.plan --model Qwen/Qwen3-0.6B-Base --text en=en.txt --text uk=uk.txt --text tr=tr.txt --out plan_dir

Loads the model, compresses one layer at a time (K and V apart) on windows that take the languages in turn, says how much a plan can gain, writes
plan_dir/llama.plan for the patched llama.cpp (LLAMA_KV_PLAN) and compares the plan with the uniform cache on windows it has not seen.
With --sens DIR it starts from sensitivities that were already measured and needs no model. See docs/KV_PLAN.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np

from . import alloc

CODES = {"en": "eng", "uk": "ukr", "de": "deu", "pl": "pol", "cs": "ces", "bg": "bul", "tr": "tur", "el": "ell"}
ENGINE = {"q4_0": 4.5, "q5_0": 5.5, "q8_0": 8.5}
SCRIPTS = pathlib.Path(__file__).resolve().parents[3] / "scripts"
SMALL = 0.1          # chosen after four models: the only one below it (EuroLLM-1.7B, 6 %) gained nothing on English
FIELDS = ["corpus", "lang", "scheme", "window", "n", "kl_sum"]


def options(target):
    """(levels to measure, options to choose from, their prices, unit of the budget)"""
    if target == "llamacpp":
        return list(ENGINE), list(ENGINE), list(ENGINE.values()), 0.5
    return list(alloc.MEASURED), list(alloc.LEVELS), [alloc.price(x) for x in alloc.LEVELS], 1.0


def read_table(path, target="sim"):
    """KL per token [elements K0.. V0.., options] of one language from a CSV of single-layer measurements."""
    measured, _, _, _ = options(target)
    s, tokens = {}, {}
    for r in csv.DictReader(open(path)):
        el, level = r["scheme"].split(":")
        s[el, level] = s.get((el, level), 0.0) + float(r["kl_sum"])
        tokens[r["window"]] = int(r["n"])
    layers = max(int(el[1:]) for el, _ in s) + 1
    try:
        t = np.array([[s[f"{k}{i}", str(x)] for x in measured] for k in "KV" for i in range(layers)]) / sum(tokens.values())
    except KeyError as e:
        raise SystemExit(f"{path}: no measurement {e.args[0]}; --target {target} needs {', '.join(map(str, measured))}")
    return alloc.monotone(t if target == "llamacpp" else alloc.complete(alloc.monotone(t)))


def make(tables, budget, target="sim"):
    """One plan for all languages (mean of their KL per token) and what the sum of the single layers predicts for it."""
    _, names, prices, unit = options(target)
    if budget < min(prices):
        raise SystemExit(f"budget {budget} is below the cheapest type: {min(prices)} bits per element"
                         + (" (q4_0). llama.cpp has no smaller cache type; use --target sim to study smaller budgets." if target == "llamacpp" else ""))
    best = alloc.allocate(np.mean(list(tables.values()), 0), prices, budget, unit)
    uniform = max(j for j, p in enumerate(prices) if p <= budget)
    n = len(best) // 2
    at = lambda t, p: float(sum(t[e, j] for e, j in enumerate(p)))
    return dict(K=[names[j] for j in best[:n]], V=[names[j] for j in best[n:]], bits_per_element=alloc.mean_price(best, prices), uniform=names[uniform],
                predicted_kl={x: dict(plan=at(t, best), uniform=at(t, [uniform] * len(best))) for x, t in tables.items()})


def cache_mib(config, bits, n_ctx):
    """Size of the cache of a model whose layers all keep n_ctx positions."""
    c = config.get_text_config()
    heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * heads * dim * n_ctx * bits / 8 / 2**20


def read_windows(tok, path, count, length):
    ids = tok(pathlib.Path(path).read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok("a")["input_ids"][:1] == [tok.bos_token_id] else []
    step = length - len(bos)
    if len(ids) < count * step:
        raise SystemExit(f"{path}: {len(ids)} tokens, {count * step} needed ({count} windows of {length}); give more text or fewer --windows")
    return [bos + ids[i * step:(i + 1) * step] for i in range(count)]


class Measure:
    """KL of cache plans in the simulator, with the code that produced the published numbers (scripts/kv_alloc_measure.py)."""

    def __init__(self, runner, rows=8):
        if not (SCRIPTS / "kv_alloc_measure.py").exists():
            raise SystemExit("measuring needs the scripts/ directory of the repository: run from a checkout (pip install -e .), or give --sens")
        sys.path.insert(0, str(SCRIPTS))
        import kv_alloc_measure as m

        self.m, self.rows, self.sweep = m, rows, m.Sweeper(runner, 128)

    def kl(self, seqs, tables):
        """(KL sums [windows, tables], scored tokens of every window); the first position of a window is not scored"""
        import torch

        out = []
        with torch.no_grad():
            for s in seqs:
                self.sweep.fp(s)
                out.append(self.sweep.kl(tables, 1, self.rows).sum(-1))
        return np.array(out), [len(s) - 2 for s in seqs]

    def sensitivities(self, seqs, path, target):
        """seqs: [(language, window)]; the CSV numbers the windows through all languages"""
        tables, start = self.m.sens_tables(self.sweep.n_layers, options(target)[0]), time.time()
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(FIELDS)
            for i, (lang, seq) in enumerate(seqs):
                kl, n = self.kl([seq], list(tables.values()))
                w.writerows(["text", lang, name, i, n[0], f"{kl[0, j]:.10g}"] for j, name in enumerate(tables))
                done = time.time() - start
                print(f"measured window {i + 1} of {len(seqs)} ({lang}), about {done / (i + 1) * (len(seqs) - i - 1) / 60:.0f} min left", flush=True)
        tmp.rename(path)

    def check(self, seqs, plan):
        """Real KL per token of the plan and of the uniform cache on windows the plan has not seen."""
        n = self.sweep.n_layers
        kl, tokens = self.kl(seqs, [self.m.plan_table(plan, n), self.m.plan_table(dict(K=[plan["uniform"]] * n, V=[plan["uniform"]] * n), n)])
        a, b = kl.sum(0) / sum(tokens)
        return dict(plan=float(a), uniform=float(b), windows=len(seqs), windows_plan_better=int((kl[:, 0] < kl[:, 1]).sum()))


def turns(windows, count):
    """The first `count` calibration windows, languages in turn: the same amount of text whatever the number of languages."""
    langs = list(windows)
    return [(langs[i % len(langs)], windows[langs[i % len(langs)]][i // len(langs)]) for i in range(count)]


def saved(sens, langs, target):
    """{name: table} from a directory: a run of this tool, or files of scripts/kv_alloc_measure.py per language."""
    own = sens / f"sens_{target}.csv"
    if own.exists():
        return {"calibration": read_table(own, target)}
    if not langs:
        raise SystemExit(f"{sens}: give --langs, the sensitivities here are kept per language")
    prefix, tables = "engine_sens" if target == "llamacpp" else "sens", {}
    for x in langs:
        path = sens / f"{prefix}_ntrex_{CODES.get(x, x)}.csv"
        if not path.exists():
            raise SystemExit(f"{sens}: no sensitivities of '{x}' for --target {target}")
        tables[x] = read_table(path, target)
    if len({t.shape for t in tables.values()}) > 1:
        raise SystemExit("the sensitivities come from models with different numbers of layers")
    return tables


def forecast(plan):
    """Share of KL the plan should remove, from single layers added up; known before the plan itself is run."""
    return float(1 - np.exp(np.mean([np.log(r["plan"] / r["uniform"]) for r in plan["predicted_kl"].values()])))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tenzo.kv.plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Hugging Face id or a local directory; with --sens only its config is read, for the size")
    ap.add_argument("--text", action="append", default=[], metavar="LANG=FILE", help="plain text of a language, UTF-8; several languages are better than one")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--target", choices=("llamacpp", "sim"), default="llamacpp", help="llamacpp: q4_0, q5_0, q8_0; sim: 2 to 256 uniform levels, simulator only")
    ap.add_argument("--budget", type=float, help="bits per cache element, overhead included; default 5.5 (= q5_0) for llamacpp, 5 (= 16 levels) for sim")
    ap.add_argument("--windows", type=int, default=16, help="calibration windows, all languages together")
    ap.add_argument("--check", type=int, default=4, help="held-out windows of each language for the comparison with the uniform cache; 0 = skip it")
    ap.add_argument("--length", type=int, default=512, help="tokens in a window")
    ap.add_argument("--n-ctx", type=int, default=8192, help="context for the size of the cache")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rows", type=int, default=8, help="caches computed at once; lower it if memory is short")
    ap.add_argument("--sens", type=pathlib.Path, help="directory with measured sensitivities; the model is not loaded")
    ap.add_argument("--langs", default="", help="with --sens: which languages to use, for example uk,pl")
    a = ap.parse_args(argv)
    budget = a.budget or {"llamacpp": 5.5, "sim": 5}[a.target]
    prices = options(a.target)[2]
    if budget < min(prices):          # refuse before any measuring
        make({"": np.zeros((2, len(prices)))}, budget, a.target)
    a.out.mkdir(parents=True, exist_ok=True)
    measure, langs = None, [x for x in a.langs.split(",") if x]
    if a.sens:
        tables = saved(a.sens, langs, a.target)
    else:
        text = dict(x.split("=", 1) for x in a.text)
        if not a.model or not text:
            raise SystemExit("give --model and at least one --text LANG=FILE, or --sens")
        from transformers import AutoTokenizer

        from .runners import HFRunner

        langs, tok = list(text), AutoTokenizer.from_pretrained(a.model)
        each = -(-a.windows // len(langs))
        windows = {x: read_windows(tok, text[x], each + a.check, a.length) for x in langs}
        measure = Measure(HFRunner(a.model, a.device, "legacy32"), a.rows)
        path = a.out / f"sens_{a.target}.csv"
        measure.sensitivities(turns(windows, a.windows), path, a.target)
        tables = {"calibration": read_table(path, a.target)}

    plan = dict(langs=langs, budget=budget, target=a.target, **make(tables, budget, a.target))
    plan["forecast"], plan["share_of_f16"] = forecast(plan), plan["bits_per_element"] / 16
    if a.model:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(a.model)
        plan.update(model=a.model, n_ctx=a.n_ctx, cache_mib=cache_mib(cfg, plan["bits_per_element"], a.n_ctx), cache_mib_f16=cache_mib(cfg, 16, a.n_ctx))
    plan["llama_cpp"] = None
    if a.target == "llamacpp":
        f = a.out / "llama.plan"
        f.write_text("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(zip(plan["K"], plan["V"]))))
        plan["llama_cpp"] = f"LLAMA_KV_PLAN={f} llama-server -m MODEL.gguf -c {a.n_ctx} -fa on -ctk q8_0 -ctv q8_0 -lv 4"
    save = lambda: (a.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    save()

    uniform = f"uniform {plan['uniform']}{'' if a.target == 'llamacpp' else ' levels'}"
    if plan["forecast"] < SMALL:
        print(f"FORECAST: a plan will hardly help this model ({plan['forecast']:.0%} less KL than {uniform}). Use the uniform cache.")
    else:
        print(f"FORECAST: a plan should help ({plan['forecast']:.0%} less KL than {uniform} at the same size, by adding up single layers).")
    if a.target == "sim" and budget < 5:
        print("Below 5 bits adding up single layers often fails: do not rely on this forecast.")
    if langs == ["en"]:
        print("Calibrated on English only: in five of five models a mixture of languages gave a better plan for other languages.")
    print(f"PLAN: {plan['bits_per_element']:.2f} bits per element, {plan['share_of_f16']:.0%} of f16"
          + (f", {plan['cache_mib']:.0f} MiB instead of {plan['cache_mib_f16']:.0f} at {a.n_ctx} tokens" if a.model else ""))
    print("K:", *plan["K"])
    print("V:", *plan["V"])
    print("RUN:", plan["llama_cpp"] or "these levels exist only in the simulator; --target llamacpp writes a plan for the engine")
    if measure and a.check:
        plan["measured_kl"] = {x: measure.check(windows[x][each:], plan) for x in langs}
        save()
        print("CHECK: KL per token on windows the plan has not seen (simulator)")
        for x, r in plan["measured_kl"].items():
            print(f"  {x}: plan {r['plan']:.4f}, {uniform} {r['uniform']:.4f}, plan better in {r['windows_plan_better']} of {r['windows']} windows"
                  + ("" if r["plan"] < r["uniform"] else "  <- NOT better, use the uniform cache"))


if __name__ == "__main__":
    main()
