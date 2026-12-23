"""Which bits for which layer: a plan of the KV cache for one model, a set of languages and a memory budget.

    python -m tenzo.kv.plan --model Qwen/Qwen3-1.7B-Base --langs uk,pl --budget 5 --text uk=uk.txt --text pl=pl.txt --out plan_dir
    python -m tenzo.kv.plan --langs uk,pl --budget 5 --sens results/2026-12-22_fix/data/qwen3-1.7b --out plan_dir

The first form loads the model, measures every layer (K and V apart) on the first --windows windows of every text and checks the plan on the next ones.
The second starts from sensitivities that were already measured and needs no model. Budget: bits per cache element, scale and minimum included
(uniform 16 levels = 5). --target llamacpp plans with the cache types q4_0, q5_0, q8_0 (4.5, 5.5, 8.5 bits) for the patched engine of
results/2026-12-22_fix/engine and prints the command. See docs/KV_PLAN.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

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

    def sensitivities(self, seqs, lang, path, target):
        tables = self.m.sens_tables(self.sweep.n_layers, options(target)[0])
        kl, n = self.kl(seqs, list(tables.values()))
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(FIELDS)
            w.writerows(["text", lang, name, i, n[i], f"{kl[i, j]:.10g}"] for j, name in enumerate(tables) for i in range(len(seqs)))
        tmp.rename(path)

    def check(self, seqs, plan):
        """Real KL per token of the plan and of the uniform cache on windows the plan has not seen."""
        n = self.sweep.n_layers
        kl, tokens = self.kl(seqs, [self.m.plan_table(plan, n), self.m.plan_table(dict(K=[plan["uniform"]] * n, V=[plan["uniform"]] * n), n)])
        a, b = kl.sum(0) / sum(tokens)
        return dict(plan=float(a), uniform=float(b), windows=len(seqs), windows_plan_better=int((kl[:, 0] < kl[:, 1]).sum()))


def run(langs, budget, target, out, sens=None, measure=None, windows=None, count=16):
    """windows: {lang: calibration windows followed by check windows}; without `measure` the CSV of `sens` are used."""
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for x in langs:
        if measure:
            path = out / f"sens_{target}_{x}.csv"
            measure.sensitivities(windows[x][:count], x, path, target)
        else:
            path = next((p for p in (sens / f"sens_ntrex_{CODES.get(x, x)}.csv", sens / f"engine_sens_ntrex_{CODES.get(x, x)}.csv", sens / f"sens_{target}_{x}.csv")
                         if p.exists() and (target == "llamacpp") == (p.name.startswith(("engine", "sens_llamacpp")))), None)
            if path is None:
                raise SystemExit(f"{sens}: no sensitivities of '{x}' for --target {target}")
        tables[x] = read_table(path, target)
    if len({t.shape for t in tables.values()}) > 1:
        raise SystemExit("the sensitivities come from models with different numbers of layers")
    plan = dict(langs=langs, budget=budget, target=target, **make(tables, budget, target))
    if measure:
        plan["measured_kl"] = {x: measure.check(windows[x][count:], plan) for x in langs}
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tenzo.kv.plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Hugging Face id or a local directory; with --sens only its config is read, for the size")
    ap.add_argument("--langs", required=True, help="comma list, for example uk,pl; one plan for all of them")
    ap.add_argument("--budget", type=float, required=True, help="bits per cache element, overhead included")
    ap.add_argument("--target", choices=("sim", "llamacpp"), default="sim")
    ap.add_argument("--sens", type=pathlib.Path, help="directory with measured sensitivities; the model is not loaded")
    ap.add_argument("--text", action="append", default=[], metavar="LANG=FILE", help="plain text of a language, UTF-8")
    ap.add_argument("--windows", type=int, default=16, help="calibration windows of each language; as many again are used for the check")
    ap.add_argument("--length", type=int, default=512, help="tokens in a window")
    ap.add_argument("--n-ctx", type=int, default=8192, help="context for the size of the cache")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args(argv)
    langs = [x for x in a.langs.split(",") if x]
    make_check = options(a.target)[2]
    if a.budget < min(make_check):          # before any measuring
        make({"": np.zeros((2, len(make_check)))}, a.budget, a.target)
    if a.sens:
        plan = run(langs, a.budget, a.target, a.out, sens=a.sens)
    else:
        text = dict(x.split("=", 1) for x in a.text)
        if not a.model or set(langs) - set(text):
            raise SystemExit("without --sens give --model and --text LANG=FILE for: " + ", ".join(x for x in langs if x not in text))
        from transformers import AutoTokenizer

        from .runners import HFRunner

        tok = AutoTokenizer.from_pretrained(a.model)
        windows = {x: read_windows(tok, text[x], 2 * a.windows, a.length) for x in langs}
        plan = run(langs, a.budget, a.target, a.out, measure=Measure(HFRunner(a.model, a.device, "legacy32"), a.rows), windows=windows, count=a.windows)
    plan["share_of_f16"] = plan["bits_per_element"] / 16
    if a.model:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(a.model)
        plan.update(model=a.model, n_ctx=a.n_ctx, cache_mib=cache_mib(cfg, plan["bits_per_element"], a.n_ctx), cache_mib_f16=cache_mib(cfg, 16, a.n_ctx))
    if a.target == "llamacpp":
        f = a.out / "llama.plan"
        f.write_text("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(zip(plan["K"], plan["V"]))))
        plan["llama_cpp"] = f"LLAMA_KV_PLAN={f} llama-server -m MODEL.gguf -c {a.n_ctx} -fa on -ctk q8_0 -ctv q8_0"
    else:
        plan["llama_cpp"] = None
    (a.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")

    print(f"{plan['bits_per_element']:.2f} bits per element, {plan['share_of_f16']:.0%} of f16"
          + (f", {plan['cache_mib']:.0f} MiB instead of {plan['cache_mib_f16']:.0f} at {a.n_ctx} tokens" if a.model else ""))
    print("K:", *plan["K"])
    print("V:", *plan["V"])
    key = "measured_kl" if "measured_kl" in plan else "predicted_kl"
    print("KL per token,", "measured on held-out windows:" if key == "measured_kl" else "predicted by adding up single layers (not measured):")
    for x, r in plan[key].items():
        print(f"  {x}: plan {r['plan']:.4f}, uniform {plan['uniform']} {r['uniform']:.4f}")
        if key == "measured_kl" and r["plan"] >= r["uniform"]:
            print(f"  {x}: the plan is NOT better than the uniform cache here, use the uniform one")
    promised = 1 - np.exp(np.mean([np.log(r["plan"] / r["uniform"]) for r in plan["predicted_kl"].values()]))
    print(f"adding up single layers promises {promised:.0%} less KL than the uniform cache" + ("; expect almost nothing from a plan for this model" if promised < SMALL else ""))
    if a.target == "sim" and a.budget < 5:
        print("below 5 bits the sum of single layers is a poor guide (it failed our check at 3 bits in every model): trust only a measured KL")
    print(plan["llama_cpp"] or "no llama.cpp command: these levels exist only in the simulator; --target llamacpp gives q4_0, q5_0, q8_0 from 4.5 bits")


if __name__ == "__main__":
    main()
