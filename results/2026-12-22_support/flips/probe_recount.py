"""Recount of the D-A22 probe from its jsonl files. Usage: python3 probe_recount.py DIR, where DIR holds {pol,deu}_{fp,u16,u8}.jsonl (commit 965123f5, probe_b1_ac83fb95/mistral-7b/LANG/SCHEME.jsonl)."""
import json,sys,numpy as np
d=sys.argv[1];F={"pol":.0663109,"deu":.0677666};L="ABCD"
def rd(f):
    r=[json.loads(x) for x in open(f)]; return [x["id"] for x in r],np.array([[x["logp_"+c] for c in L] for x in r]).argmax(1),np.array([L.index(x["answer"]) for x in r])
ch={};dl={}
for l in F:
    i,a,y=rd(f"{d}/{l}_fp.jsonl")
    for s in("u16","u8"):
        j,b,_=rd(f"{d}/{l}_{s}.jsonl"); assert i==j and len(set(i))==3000
        print(l,s,"acc %.2f -> %.2f"%(100*(a==y).mean(),100*(b==y).mean()),"changed %.4f"%(a!=b).mean(),"R %.3f"%((a!=b).mean()/F[l]))
        if s=="u8": ch[l]=(a!=b);dl[l]=(a==y)*1-(b==y)*1; ids=i if l=="pol" else ids; same=ids==i
print("same questions in both languages",same)
c=np.stack([ch[l] for l in F]);e=np.stack([dl[l] for l in F]);k=lambda c,e:e.mean()/c.mean()**2
print("D %.4f net %.3f k %.3f"%((e!=0).sum()/c.sum(),100*e.mean(),k(c,e)))
r=np.random.default_rng(1);o=[]
for _ in range(10000):
    q=r.integers(0,3000,3000);o.append((100*e[:,q].mean(),k(c[:,q],e[:,q])))
print("95%",np.percentile(o,[2.5,97.5],axis=0).T.round(3).tolist())
