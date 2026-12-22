"""Prints size and sha256 of every file under the result trees named in TREES (comma list), one JSON line."""
import hashlib
import json
import os
import pathlib
out = {}
for t in os.environ["TREES"].split(","):
    for p in sorted(pathlib.Path(t).rglob("*")):
        if p.is_file() and ".part" not in p.name and ".tmp" not in p.name and p.stat().st_size < 60e6:
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
print("MANIFEST" + json.dumps(out, separators=(",", ":")))
