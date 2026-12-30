#!/usr/bin/env python3
"""A copy of an outputs.jsonl for git: no raw FLORES texts there. A row whose hyp or raw_text holds a whole FLORES sentence
(the model repeated it) loses those two fields and ids, which give the text back through the tokenizer (core 74); the unchanged
file stays in the mirror and its sha256 in manifest.sha256. A row cut earlier is cut again, so a copy can be brought up to date.
    redact_flores.py SRC DST      prints "N rows removed" """
import json
import pathlib
import re
import sys
import tarfile

MARK = "[removed: repeats a FLORES sentence]"
ARCHIVE = pathlib.Path.home() / "tenzo-refs/datasets/flores200/flores200_dataset.tar.gz"

found = set()
with tarfile.open(ARCHIVE) as tar:
    for m in tar.getmembers():
        if re.search(r"/(dev|devtest)/(eng_Latn|pol_Latn|deu_Latn|ukr_Cyrl|bul_Cyrl)\.(dev|devtest)$", m.name):
            found |= {x.strip() for x in tar.extractfile(m).read().decode("utf-8").splitlines() if len(x.strip()) > 30}
assert len(found) > 5000, f"FLORES sentences not read: {len(found)}"

out, changed = [], 0
for line in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines(keepends=True):
    row = json.loads(line)
    if MARK in (row.get("hyp"), row.get("raw_text")) or any(s in row.get(k, "") for k in ("hyp", "raw_text") for s in found):
        row.update({k: MARK for k in ("hyp", "raw_text") if k in row})
        if "ids" in row:
            row["ids"] = []
        line, changed = json.dumps(row, ensure_ascii=False) + "\n", changed + 1
    out.append(line)
pathlib.Path(sys.argv[2]).write_text("".join(out), encoding="utf-8")
print(f"{changed} rows removed")
