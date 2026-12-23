"""Amendment L-A6: verdicts of L4 when the harm is equal in every language, on the screening baselines.  python scripts/long_baseline_sim.py logit|share SEED"""
import sys,os,collections,numpy as np
sys.path.insert(0,"scripts"); import long_needle_analyze as A
A.NB=1000; R=os.path.expanduser("~/tenzo-refs/long-raw/colab/needle/"); kind=sys.argv[1]
ms=("llama-3.1-8b","qwen2.5-7b","gemma-3-4b"); B={m:A.load(R+m+".screen.8192") for m in ms}
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); rng=np.random.default_rng(int(sys.argv[2]))
from statistics import NormalDist as N; ph=np.vectorize(N().inv_cdf)
f=lambda p:np.clip(p,.02,.98)
base={(m,l):(f(B[m][l,"f16"][0].mean()),f(B[m][l,"f16"][1].mean())) for m in ms for l in A.LANGS}
for strength in ((.3,1.,3.) if kind=="logit" else (.93,.7,.35)):
    v=collections.Counter(); g=[]; sh=[]
    for _ in range(100):
        M={}
        for m in ms:
            M[m]={}
            for l in A.LANGS:
                x=.8*rng.normal(size=(100,5))+.6*rng.normal(size=(100,1)); u=rng.random((100,5)); p=np.array([base[m,l][0]]*4+[base[m,l][1]])
                ok=x<ph(p)
                q=(x<ph(sg(lg(p)-strength))) if kind=="logit" else ok&(u<strength)
                for c,o in(("f16",ok),("q4_0",q)): o=o.astype(float); M[m][l,c]=(o[:,:4],o[:,4],np.ones(100),-np.ones((100,4)))
        r=A.analyze(M,["gemma-3-4b"])["conditions"]["q4_0"]; v[r["L4_rule"]]+=1; g.append(r["gamma"][0]); sh.append(r["gamma_share"][0])
    print(kind,strength,"drop",round(-r["delta"][0],3),"gamma points",round(np.mean(g),3),"gamma share",round(np.mean(sh),3),dict(v))
