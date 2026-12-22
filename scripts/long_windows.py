#!/usr/bin/env python3
"""Windows of the context-length study (results/2026-12-22_long/PLAN.md): NTREX documents joined in one order for every language, cut at segment boundaries.

    python scripts/long_windows.py --ntrex DIR --ref LLAMA3_TOKENIZER.json --write            # choose the windows (once), writes windows.json
    python scripts/long_windows.py --ntrex DIR --tok GROUP=tokenizer.json ... --meta          # token counts and sha256 of the ids of every group

No text and no ids are committed: windows.json holds segment numbers, the ids are rebuilt from the pinned NTREX files and the pinned tokenizer, and compared by hash.

A window is one scored block (the last segments of one document) and these contexts, all made of whole segments, the same segments in every language:
  A<C>   the stream right before the block, about C reference tokens of English (A256 lies inside the document of the block)
  F4096  a foreign stream (it ends at a document boundary half the corpus away) + the segments of A256, about 4096 in total
  P4096  the ids of A256, all position ids shifted by len(F4096) - len(A256): positions of the long context without its tokens
"""
import argparse
import hashlib
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
WIN = ROOT / "results/2026-12-22_long/windows.json"
META = ROOT / "results/2026-12-22_long/ids_meta.json"
LENGTHS = (256, 512, 1024, 2048, 4096)
BLOCK, N_WIN, SEED = 192, 32, 20261222
FILES = {"eng": "src.eng", "ukr": "ref.ukr", "pol": "ref.pol", "ces": "ref.ces", "deu": "ref.deu"}
SHA = {"eng": "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc", "ukr": "310112858e242ee930f53b2c00092b513dc7b4d2327ae6bb19e411a03c044db9",
       "pol": "95fb2e4b00a41847015eebda8821d52eadb60479507e179e575e3c706e353b77", "ces": "2195d2ebf7e6ea69246681765cb1e274d9b4ba038d55ebd057d93eb60a8c5a93",
       "deu": "259d7406a07b63e6b5b9c4a22fb76b85e2578a3fa0a4e541a50f4f7348e5c1b2", "docs": "88a8b0ff1eae47e83f60dcde01075b8c87d75ced59ca09e0af1eb539958e05d5"}
URL = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/"


def load(d, download=False):
    """{lang: 1997 segments}, document number of every segment."""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in SHA:
        name = "DOCUMENT_IDS.tsv" if k == "docs" else f"newstest2019-{FILES[k]}.txt"
        if download and not (d / name).exists():
            import urllib.request
            import os
            part = d / f"{name}.{os.getpid()}"            # several processes may start at once: never leave a half-written file under the final name
            urllib.request.urlretrieve(URL + ("" if k == "docs" else "NTREX-128/") + name, part)
            os.replace(part, d / name)
        raw = (d / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SHA[k], name
        out[k] = [x.strip() for x in raw.decode("utf-8").rstrip("\n").split("\n")]
        assert len(out[k]) == 1997, (name, len(out[k]))
    names = [x.split("\t")[0] for x in out.pop("docs")]
    doc, n = [], -1
    for i, x in enumerate(names):
        n += i == 0 or x != names[i - 1]
        doc.append(n)
    return out, doc


class Pieces:
    """Token ids of every segment, encoded on its own, so a block has the same ids behind every context. Inside a document a segment carries the space in front of
    it; the last segment of a document carries the blank line after it (".\n\n" is one token in most vocabularies)."""

    def __init__(self, tok, lines, doc):
        self.tok, self.lines, self.doc = tok, lines, doc
        self.memo = {}

    def raw(self, i, first=False, last=False):
        d, N = self.doc, len(self.doc)
        return ("" if first or d[i] != d[i - 1] else " ") + self.lines[i] + ("\n\n" if d[i] != d[(i + 1) % N] and not last else "")

    def piece(self, i, first=False, last=False):
        k = self.raw(i, first, last)
        if k not in self.memo:
            self.memo[k] = self.tok.encode(k, add_special_tokens=False).ids
        return self.memo[k]

    def ids(self, segs):
        return [t for j, i in enumerate(segs) for t in self.piece(i, j == 0)]

    def text(self, ctx, block):
        return "".join(self.raw(i, j == 0) for j, i in enumerate(ctx)) + "".join(self.raw(i, last=i == block[1] - 1) for i in range(*block))


def back(n_tok, end, target):
    """Segments (ring order) right before segment `end` whose English reference token count is closest to target."""
    N, segs, s, i = len(n_tok), [], 0, end
    while True:
        i = (i - 1) % N
        if s + n_tok[i] - target > target - s:
            return segs[::-1], s
        segs.append(i)
        s += n_tok[i]


def choose(P):
    doc, N = P.doc, len(P.doc)
    n_tok = [len(P.piece(i)) for i in range(N)]
    starts = [i for i in range(N) if i == 0 or doc[i] != doc[i - 1]] + [N]
    cand = []
    for d in range(len(starts) - 1):
        a, e = starts[d], starts[d + 1]
        b, s = e, 0
        while b > a and s < BLOCK:
            b -= 1
            s += n_tok[b]
        segs, n = back(n_tok, b, 256)
        if s >= BLOCK and segs and segs[0] >= a and segs[-1] < b and all(doc[i] == d for i in segs):
            cand.append((d, b, e))
    total = len(cand)
    random.Random(SEED).shuffle(cand)
    wins = []
    for d, b, e in cand[:N_WIN]:
        w = dict(doc=d, block=[b, e], ref_tokens=dict(block=sum(n_tok[b:e])), arms={})
        for C in LENGTHS:
            segs, n = back(n_tok, b, C)
            w["arms"][f"A{C}"], w["ref_tokens"][f"A{C}"] = [segs[0], len(segs)], n
        own = w["arms"]["A256"]
        half = min(starts[:-1], key=lambda s: abs((s - b) % N - N // 2))       # a document boundary half the ring away
        segs, n = back(n_tok, half, w["ref_tokens"]["A4096"] - w["ref_tokens"]["A256"])
        A = {(w["arms"]["A4096"][0] + j) % N for j in range(w["arms"]["A4096"][1])} | set(range(b, e))
        assert not A & set(segs), "the foreign stream overlaps the own one"
        w["foreign"], w["ref_tokens"]["F4096"] = [segs[0], len(segs)], n + w["ref_tokens"]["A256"]
        assert own[1] >= 1
        wins.append(w)
    return dict(seed=SEED, block_min=BLOCK, eligible_documents=total, documents=len(starts) - 1, windows=wins)


def run(r, N=1997):
    return [(r[0] + j) % N for j in range(r[1])]


def build(P, w, bos):
    """{arm: (ids, shift of the position ids)}, number of scored tokens. The block is the tail of every arm."""
    head = [] if bos is None else [bos]
    blk = [t for i in range(*w["block"]) for t in P.piece(i, last=i == w["block"][1] - 1)]
    arms = {a: (head + P.ids(run(r)) + blk, 0) for a, r in w["arms"].items()}
    # the foreign stream ends with a blank line, so the own part has exactly the ids of A256
    arms["F4096"] = (head + P.ids(run(w["foreign"])) + P.ids(run(w["arms"]["A256"])) + blk, 0)
    arms["P4096"] = (arms["A256"][0], len(arms["F4096"][0]) - len(arms["A256"][0]))
    return arms, len(blk)


def digest(arms):
    return hashlib.sha256(json.dumps({k: [v[0], v[1]] for k, v in sorted(arms.items())}).encode()).hexdigest()


def describe(job):
    """Counts, hash and the two checks of one (tokenizer, language): decode(ids) == text (up to NFC, which Qwen's tokenizer applies), ids == encode(whole text)."""
    import unicodedata
    from tokenizers import Tokenizer
    ntrex, g, path, bos, lang = job
    lines, doc = load(ntrex)
    tok = Tokenizer.from_file(path)
    P, W = Pieces(tok, lines[lang], doc), json.loads(WIN.read_text())["windows"]
    n, h, nfc, canon = {}, [], 0, 0
    for w in W:
        arms, nb = build(P, w, bos)
        h.append(digest(arms))
        for k, (ids, sh) in arms.items():
            n.setdefault(k, []).append(len(ids) - nb)
        n.setdefault("block", []).append(nb)
        t, e = P.text(run(w["arms"]["A4096"]), w["block"]), arms["A4096"][0][bos is not None:]
        d = tok.decode(e, skip_special_tokens=False)
        assert d == t or d == unicodedata.normalize("NFC", t), (g, lang, w["doc"])
        nfc += d != t
        canon += tok.encode(t, add_special_tokens=False).ids == e
    return dict(tokens_mean={k: round(sum(v) / len(v), 1) for k, v in n.items()}, longest=max(x + y for k in ("A4096", "F4096") for x, y in zip(n[k], n["block"])),
                windows_changed_by_nfc=nfc, same_as_whole_text_encoding=canon, sha256=hashlib.sha256("".join(h).encode()).hexdigest())


def main():
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrex", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--tok", nargs="*", default=[])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--meta", action="store_true")
    a = ap.parse_args()
    lines, doc = load(a.ntrex)
    if a.write:
        r = choose(Pieces(Tokenizer.from_file(a.ref), lines["eng"], doc))
        r["reference_tokenizer_sha256"] = hashlib.sha256(pathlib.Path(a.ref).read_bytes()).hexdigest()
        WIN.write_text(json.dumps(r, indent=None, separators=(",", ":")).replace('{"doc"', '\n{"doc"') + "\n")
        print("eligible", r["eligible_documents"], "of", r["documents"])
    if a.meta:
        W = json.loads(WIN.read_text())["windows"]
        bosof = {}
        for p in ("2026-12-22_bits", "2026-12-22_support"):
            bosof.update({g: (m["bos"], m["tokenizer_json_sha256"]) for g, m in json.loads((ROOT / f"results/{p}/ids_meta.json").read_text())["groups"].items()})
        meta = json.loads(META.read_text()) if META.exists() else {}
        jobs = []
        for x in a.tok:
            g, path = x.split("=", 1)
            assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() == bosof[g][1], g
            meta[g] = dict(bos=bosof[g][0], tokenizer_json_sha256=bosof[g][1], langs={})
            jobs += [(a.ntrex, g, path, bosof[g][0], lang) for lang in FILES]
        import multiprocessing
        with multiprocessing.Pool(2) as pool:
            for (_, g, _, _, lang), m in zip(jobs, pool.imap(describe, jobs)):
                meta[g]["langs"][lang] = m
                print(g, lang, m["tokens_mean"], m["longest"], "nfc", m["windows_changed_by_nfc"], "canonical", m["same_as_whole_text_encoding"], flush=True)
        META.write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
