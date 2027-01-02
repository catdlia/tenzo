"""Recount of the D-A22 accuracy check (no compression) from the jsonl files. Usage: python3 check_recount.py CHECK_DIR PROBE_DIR; CHECK_DIR/MODEL/LANG/fp.jsonl, PROBE_DIR/{pol,deu}_fp.jsonl (965123f5)."""
import json,sys,glob,os,numpy as np
L="ABCD"
def rd(f):
    r=[json.loads(x) for x in open(f)];return [x["id"] for x in r],np.array([[x["logp_"+c] for c in L] for x in r]),np.array([L.index(x["answer"]) for x in r])
base={l:rd(f"{sys.argv[2]}/{l}_fp.jsonl") for l in("pol","deu")}
g=np.random.default_rng(1)
for f in sorted(glob.glob(sys.argv[1]+"/**/fp.jsonl",recursive=True)):
    l=f.split("/")[-2];i,p,y=rd(f);a=p.argmax(1);ok=a==y;n=len(y)
    b=g.binomial(n,ok.mean(),10000)/n
    s=dict(zip(base[l][0],zip(base[l][1].argmax(1),base[l][2])));q=[(ok[j],s[k][0]==s[k][1]) for j,k in enumerate(i) if k in s];q=np.array(q)
    print("/".join(f.split("/")[-3:-1]),n,len(set(i)),"acc %.1f [%.1f %.1f]"%(100*ok.mean(),*np.percentile(100*b,[2.5,97.5])),"pred",np.round(100*np.bincount(a,minlength=4)/n).astype(int),"gold",np.round(100*np.bincount(y,minlength=4)/n).astype(int),"mass %.2f"%np.median(np.exp(p).sum(1)),"shared with base %d: %.1f vs base %.1f"%(len(q),*(100*q.mean(0))))
