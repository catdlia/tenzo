"""Exploratory, for the first interim commit ab3843f (5 models) only; later data: recount_bits_extra.py. B1 without one family, and Ukrainian minus German; uses recount_bits.py. Run from the repository root."""
import sys; sys.path.insert(0,'scripts')
import numpy as np, recount_bits as rb
ref=rb.git("rev-parse","ab3843f").strip(); M=rb.load(ref); rng=np.random.default_rng(0)
W=np.stack([np.bincount(r,minlength=32) for r in rng.integers(0,32,(10000,32))]).astype(float); one=np.ones((1,32)); ms=sorted(M)
for c in ("ntrex","flores"):
  for v in "ab":
    P={l:np.array([rb.delta(M[m]["T"],c,v,l,16,one)[0][0] for m in ms]) for l in("ukr","deu")}; B={l:np.stack([rb.delta(M[m]["T"],c,v,l,16,W)[0] for m in ms]) for l in("ukr","deu")}
    for name,p,b in (("UK",P["ukr"],B["ukr"]),("UK-DE",P["ukr"]-P["deu"],B["ukr"]-B["deu"])):
      for drop in [None]+list(range(5)):
        keep=[i for i in range(5) if i!=drop]
        if drop is not None and name=="UK-DE" and drop!=4: continue
        i=np.random.default_rng(1).integers(0,len(keep),(10000,len(keep))); x=b[keep]; bb=np.take_along_axis(x.T,i,1).mean(1)
        print(c,v,name,"all" if drop is None else "without "+ms[drop],f"{p[keep].mean():+.3f} [{np.percentile(bb,2.5):+.3f},{np.percentile(bb,97.5):+.3f}]",f"median {np.median(p[keep]):+.3f}")
