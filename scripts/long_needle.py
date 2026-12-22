#!/usr/bin/env python3
"""Needle questions on the material of ONERULER (github.com/mungg/OneRuler, MIT, pinned) for llamacpp_needle (results/2026-12-22_long/PLAN.md, part 2).

    python scripts/long_needle.py make  --oneruler DIR --tokenizer DIR_OR_REPO --lang pl --tokens 8192 --contexts 100 --out needle_pl.txt
    python scripts/long_needle.py score --oneruler DIR --tokenizer DIR_OR_REPO --lang pl --key needle_pl.key.json --tsv pl_f16.tsv ... --out scores.csv

Differences from the authors' generator: the haystack starts at a random sentence (theirs always takes the beginning of the book), 8 needles per context (four keys with one
number, one key with four numbers), 6 questions per context. Key numbers, values, depths and the relative place in the book are the same in every language.
Texts, prompts and answers are never committed: the key file holds noun numbers and values, the score file holds 0/1 and log p.
"""
import argparse
import csv
import glob
import hashlib
import importlib.util
import json
import pathlib
import random
import re

COMMIT = "a3fe6af862dc4b30794afc0a8f3d4f60758cecfa"
LANGS = ("en", "pl", "uk", "cs")
N_PREDICT = 96
MK, MV = 4, 4
DEPTHS = [round(100 * i / 39) for i in range(40)]        # np.linspace(0, 100, 40) of the authors, rounded
TYPES = ["mk"] * MK + ["mv", "none"]


def nouns(root):
    rows = list(csv.DictReader(open(root / "data/vocab/100_noun_list_translated.tsv", encoding="utf-8"), delimiter="\t"))
    ok = [i for i in range(len(rows)) if all(sum(r[l].strip().lower() == rows[i][l].strip().lower() for r in rows) == 1 for l in LANGS)]
    return rows, ok


def sentences(root, lang):
    book = "".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(str(root / f"data/books/{lang}/*.txt"))))
    return [s.strip() for s in re.split(r"(?<=[?.!])\s+", re.sub(r"\s+", " ", book).strip())]    # the authors' splitter when stanza is absent


def spec(i, seed, ok):
    """What does not depend on the language."""
    r = random.Random(f"{seed}/{i}")
    keys = r.sample(ok, MK + 2)                          # four single keys, the key with four values, the absent key
    vals = r.sample(range(10 ** 6, 10 ** 7), MK + MV)
    needles = [(keys[j], vals[j]) for j in range(MK)] + [(keys[MK], v) for v in vals[MK:]]
    r.shuffle(needles)
    return dict(id=i, keys=keys, values=vals, needles=needles, depths=sorted(r.sample(DEPTHS, len(needles))), place=r.random())


def build(sp, T, sents, rows, lang, n_sent):
    N = len(sents)
    start = int(sp["place"] * N)
    hay = [sents[(start + j) % N] for j in range(n_sent)]
    out, last = [], 0
    for (k, v), d in zip(sp["needles"], sp["depths"]):
        p = int(n_sent * d / 100)
        out += hay[last:p] + [T["needle_numbers"].format(key=rows[k][lang].strip(), value=v).rstrip() + "."]
        last = p
    return " ".join(out + hay[last:])


def question(T, word):
    return (T["question_single_numbers"].format(query1=word) + " " + T["please_list"] + " " + T["if_no_numbers"] + T["answer_prefix"] + " " + T["answer_numbers"])


def answer_open(T):
    return re.match(r"\s*<[^>]+>", T["answer_numbers"]).group(0) + " "


def make(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)
    root = pathlib.Path(a.oneruler)
    T = json.loads((root / f"data/prompt/{a.lang}/niah.txt").read_text(encoding="utf-8"))
    rows, ok = nouns(root)
    sents = sentences(root, a.lang)
    enc = lambda t: tok.encode(t, add_special_tokens=False)

    def chat(user):
        s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return s

    lines, key, h = [], [], hashlib.sha256()
    n_tok = [len(x) for x in tok(sents, add_special_tokens=False)["input_ids"]]
    for i in range(a.first, a.first + a.contexts):
        sp = spec(i, a.seed, ok)
        words = [rows[k][a.lang].strip() for k in sp["keys"]]
        qs = [question(T, w) for w in words]             # order: 4 x mk, mv, none
        prompts = lambda n: [chat(T["task"].format(context=build(sp, T, sents, rows, a.lang, n)) + q) for q in qs]
        # the number of sentences for which the longest prompt + the answer budget just fits: guess from the sentence lengths, correct with the true count
        s0, longest = int(sp["place"] * len(sents)), max(range(6), key=lambda j: len(enc(qs[j])))
        prompt = lambda n, j: chat(T["task"].format(context=build(sp, T, sents, rows, a.lang, n)) + qs[j])
        limit, n, seen = a.tokens - N_PREDICT, 0, {}
        room = limit - len(enc(prompt(0, longest)))
        while room > 0:
            room -= n_tok[(s0 + n) % len(sents)]
            n += 1
        while True:
            seen[n] = seen.get(n) or len(enc(prompt(n, longest)))
            if seen[n] <= limit and seen.get(n + 1, 0) > limit:
                break
            d, step = limit - seen[n], 0                 # tokens to add (> 0) or to remove
            if d >= 0:
                while d >= 0:
                    d -= n_tok[(s0 + n + step) % len(sents)]
                    step += 1
                n += max(1, step - 1)
            else:
                while d < 0:
                    step += 1
                    d += n_tok[(s0 + n - step) % len(sents)]
                n -= step
            if len(seen) > 12:                           # the guess oscillates: take the best that fits
                n = max(k for k, v in seen.items() if v <= limit)
                break
        p0 = prompt(n, 0)
        for (k, v) in sp["needles"]:                     # gate G-E3
            assert p0.count(str(v)) == 1
        at = p0.index(qs[0])
        head, tail = p0[:at], p0[at + len(qs[0]):]
        full = lambda t: enc(head + t)                   # canonical ids of a whole prompt
        base = full(qs[0] + tail)
        H = enc(head)
        cut = next(j for j in range(len(H) + 1) if j == len(H) or base[j] != H[j])   # ids of the head that do not depend on what follows
        back = 0 if cut == len(H) else len(tok.decode(H[cut:]))                          # characters of the head that merge with the question
        rest = lambda t: enc(head[len(head) - back:] + t)
        ids = [rest(q + tail) for q in qs]
        if i == a.first or i % 25 == 0:                  # tails encoded alone == tails of the whole prompt
            assert all(H[:cut] + x == full(q + tail) for x, q in zip(ids, qs)), "the split changes the ids"
        lines.append(f"C {i} " + " ".join(map(str, H[:cut])))
        gold = [[v] for v in sp["values"][:MK]] + [sp["values"][MK:], []]
        for j, x in enumerate(ids):
            lines.append(f"Q {j} " + " ".join(map(str, x)))
            if TYPES[j] == "mk":
                f_ids, h_ids = rest(qs[j] + tail + answer_open(T) + str(gold[j][0])), rest(qs[j] + tail + answer_open(T).rstrip())
                c = next((t for t in range(len(h_ids)) if f_ids[t] != h_ids[t]), len(h_ids))
                assert f_ids[:len(x)] == x and c > len(x)
                lines.append(f"G {j} {len(f_ids) - c} " + " ".join(map(str, f_ids[len(x):])))
        key.append(dict(id=i, nouns=sp["keys"], gold=gold, depths=sp["depths"], place=round(sp["place"], 6), sentences=n, tokens=cut + max(map(len, ids)), shared=cut))
        h.update((p0 + "\n".join(qs)).encode())
    out = pathlib.Path(a.out)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".key.json").write_text(json.dumps(dict(oneruler=COMMIT, lang=a.lang, seed=a.seed, tokens=a.tokens, tokenizer=a.tokenizer, revision=a.revision, book_sentences=len(sents), nouns_used=len(ok),
                                                            prompts_sha256=h.hexdigest(), contexts=key)).replace('{"id"', '\n{"id"') + "\n")
    print(a.lang, "contexts", len(key), "tokens", min(k["tokens"] for k in key), max(k["tokens"] for k in key), "shared", min(k["shared"] for k in key), "book tokens", sum(n_tok))


def evaluator(root):
    s = importlib.util.spec_from_file_location("oneruler_evaluate", root / "eval/evaluate.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def score(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.revision)
    ev = evaluator(pathlib.Path(a.oneruler))
    key = {c["id"]: c for c in json.loads(pathlib.Path(a.key).read_text())["contexts"]}
    new = not pathlib.Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["run", "lang", "context", "question", "type", "official", "in_tags_joined", "says_none", "stop", "gold_n", "gold_lp", "answer_tokens", "answer_sha16"])
        for t in a.tsv:
            name = pathlib.Path(t).stem
            for r in csv.DictReader(open(t), delimiter="\t"):
                c, q = key[int(r["context"])], int(r["question"])
                txt = tok.decode([int(x) for x in r["ids"].split()], skip_special_tokens=True)
                m = re.search(r"<\s*([^\W\d_]+)\s*>(.*?)(?:<\s*/|$)", txt, re.S)
                part = re.sub(r"(?<!\d)\d{1,3}(?:[ ,.\u00a0\u202f']\d{3})+(?!\d)", lambda x: re.sub(r"\D", "", x.group(0)), m.group(2) if m else txt)       # thousands separators joined
                none = ev.compare_none(a.lang, [], txt)
                f1 = (lambda x: ev.compare_none(a.lang, [], x)) if TYPES[q] == "none" else (lambda x: ev.compare_numbers(a.lang, c["gold"][q], x))
                w.writerow([name, a.lang, c["id"], q, TYPES[q], int(f1(txt)), int(f1(part)), int(none), r["stop"], r["gold_n"], r["gold_lp_sum"], len(r["ids"].split()), hashlib.sha256(txt.encode()).hexdigest()[:16]])


def selftest(a):
    """G-E4: the imported evaluator behaves as described in the plan; specs do not depend on the language."""
    ev = evaluator(pathlib.Path(a.oneruler))
    assert ev.compare_numbers("en", [1234567], "<Answer> 1234567 </Answer>") and not ev.compare_numbers("en", [1234567], "1234567 or none")
    assert not ev.compare_numbers("pl", [1234567], "1234567 7654321") and ev.compare_numbers("uk", [11, 22], "22, 11") and not ev.compare_numbers("uk", [11, 22], "22")
    assert ev.compare_none("uk", [], "<Відповідь> немає </Відповідь>") and not ev.compare_none("cs", [], "1234567")
    root = pathlib.Path(a.oneruler)
    rows, ok = nouns(root)
    T = {l: json.loads((root / f"data/prompt/{l}/niah.txt").read_text(encoding="utf-8")) for l in LANGS}
    for l in LANGS:
        S = sentences(root, l)
        sp = spec(3, 1, ok)
        t = build(sp, T[l], S, rows, l, 60)
        assert all(t.count(str(v)) == 1 for v in sp["values"]) and len(set(sp["values"])) == 8, l
        assert sum(t.count(rows[k][l].strip()) > 0 for k in sp["keys"][:5]) == 5
        print(l, len(S), "nouns", len(ok), repr(answer_open(T[l])))
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("make", "score", "selftest"))
    ap.add_argument("--oneruler", required=True, help="the directory OneRuler inside a checkout of the pinned commit")
    ap.add_argument("--tokenizer")
    ap.add_argument("--revision")
    ap.add_argument("--lang", choices=LANGS)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--contexts", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seed", default="main")
    ap.add_argument("--key")
    ap.add_argument("--tsv", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    dict(make=make, score=score, selftest=selftest)[a.cmd](a)


if __name__ == "__main__":
    main()
