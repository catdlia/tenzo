"""Embed ids and signs into kernel.py."""
import base64, glob, hashlib, json, os, textwrap, zlib
ids = {os.path.basename(f)[6:-4]: [[int(t) for t in l.split()] for l in open(f)] for f in sorted(glob.glob("ids/*.ids"))}
raw = json.dumps(ids, separators=(",", ":")).encode()
s = open("kernel.tmpl").read()
for d in (64, 128):
    v = json.load(open("signs_%d.json" % d)); assert len(v) == d and set(v) == {1, -1}
    s = s.replace("@S%d@" % d, textwrap.fill(json.dumps(v), 105, subsequent_indent=" " * 9))
s = s.replace("@SHA@", hashlib.sha256(raw).hexdigest())
s = s.replace("@IDS@", "\n".join(textwrap.wrap(base64.b64encode(zlib.compress(raw, 9)).decode(), 120)))
open("kernel.py", "w").write(s)
print(len(s))
