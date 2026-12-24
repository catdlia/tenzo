"""Third sibling pair with quantized weights: the split against the base, and the control on untaught languages.
python bits_weights_base.py           -> weights_base_7b.json   (description, made after the verdict of PLAN section 15)
python bits_weights_base.py control   -> weights_control_7b.json (rule in PLAN.md, written before the Czech and Turkish data)"""
import csv,json,pathlib,sys,numpy as np
S=pathlib.Path(__file__).resolve().parents[1]/'results/2026-12-22_support'; R=str(S/'wq_siblings')+'/'
CONTROL=sys.argv[1:]==['control']
G=[8,11,16,23,32,64]; b=np.log2(G); X=('eng','pol','deu','ukr')+(('ces','tur') if CONTROL else ()); M=('bielik-7b','leolm-7b') if CONTROL else ('mistral-7b','bielik-7b','leolm-7b')
def load(m,x):
    k=np.zeros((6,32)); n=np.zeros(32); lp=np.zeros(32); c=0
    for r in csv.DictReader(open(R+f'{m}.legacy32/ntrexwq_{x}.csv')):
        i=int(r['window']); c+=1; k[G.index(int(r['scheme'][1:])),i]=float(r['kl_sum']); n[i]=int(r['n']); lp[i]=-float(r['lp_fp_sum'])
    assert c==192; return k,n,lp
D={m:{x:load(m,x) for x in X} for m in M}
for m in M:                                                              # gates: tokens and NLL of the cache runs, KL falls with the level
    H={}
    for r in csv.DictReader(open(S/f'data/{m}.legacy32/windows.csv')):
        if r['corpus']=='ntrex' and r['variant']=='a' and r['scheme']=='fp': H[r['lang'],int(r['window'])]=(int(r['n']),float(r['nfp']))
    for x in X:
        k,n,lp=D[m][x]; assert np.isfinite(k).all() and (np.diff(k.sum(1))<0).all() and all(n[i]==H[x,i][0] and abs(lp[i]/H[x,i][1]-1)<1e-3 for i in range(32)),(m,x)
def lk(m,x,w): k,n,_=D[m][x]; return np.log(k[:,w].sum(1)/n[w].sum())
def ex(m,x,w):
    y=lk(m,x,w); t=lk(m,'eng',w)[2]
    if t<y[-1]: v=b[-1]+(t-y[-1])*(b[-1]-b[-2])/(y[-1]-y[-2])
    elif t>y[0]: v=b[0]+(t-y[0])*(b[1]-b[0])/(y[1]-y[0])
    else: v=np.interp(-t,-y,b)
    return float(np.clip(v-4,-1,2))
def split(w):
    e={(m,x):ex(m,x,w) for m in M for x in X[1:]}; B,P,L=M
    o={f'{m} {x}':e[m,x] for m in M for x in X[1:]}
    o['PL cheaper in Bielik vs base']=e[B,'pol']-e[P,'pol']; o['PL dearer in LeoLM vs base']=e[L,'pol']-e[B,'pol']
    o['DE cheaper in LeoLM vs base']=e[B,'deu']-e[L,'deu']; o['DE dearer in Bielik vs base']=e[P,'deu']-e[B,'deu']
    o['mean cheaper']=(o['PL cheaper in Bielik vs base']+o['DE cheaper in LeoLM vs base'])/2
    o['mean dearer']=(o['PL dearer in LeoLM vs base']+o['DE dearer in Bielik vs base'])/2
    o['share cheaper']=o['mean cheaper']/(o['mean cheaper']+o['mean dearer'])
    o['UK Bielik-base']=e[P,'ukr']-e[B,'ukr']; o['UK LeoLM-base']=e[L,'ukr']-e[B,'ukr']
    for m in(P,L):
        for x in X: o[f'KL16 ratio {m}/base {x}']=float(np.exp(lk(m,x,w)[2]-lk(B,x,w)[2]))
    return o
def control(w):
    d={x:ex('bielik-7b',x,w)-ex('leolm-7b',x,w) for x in X[1:]}                     # > 0: dearer in Bielik
    o={f'dearer in Bielik {x}':d[x] for x in d}; U=('ukr','ces','tur')
    for name,u in dict(all=U,**{f'without_{x}':tuple(y for y in U if y!=x) for x in U},**{f'only_{x}':(x,) for x in U}).items():
        s=np.mean([d[x] for x in u]); o[f'DE net {name}']=d['deu']-s; o[f'PL net {name}']=s-d['pol']
    o['effect']=(d['deu']-d['pol'])/2; o['largest untaught contrast']=max(abs(d[x]-d[y])/2 for x in U for y in U); o['effect - largest contrast']=o['effect']-o['largest untaught contrast']; o['untaught spread, SD']=float(np.std([d[x] for x in U],ddof=1))
    return o
f=control if CONTROL else split
a=np.arange(32); p=f(a); rng=np.random.default_rng(0); Z=[f(rng.integers(0,32,32)) for _ in range(10000)]
out={}
for k in p:
    lo,hi=np.percentile([z[k] for z in Z],[2.5,97.5]); out[k]=dict(point=p[k],lo=lo,hi=hi); print(f'{k:34}{p[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]')
if CONTROL:
    v=lambda k: 'узгоджується' if out[k]['lo']>0 else 'немає' if out[k]['hi']<.12 else 'не розрізнено'
    for t in ('DE','PL'):
        V={v(f'{t} net {c}') for c in ('all','without_ukr','without_ces','without_tur')}; out['verdict_'+t]=V.pop() if len(V)==1 else 'не розрізнено'; print(t,out['verdict_'+t])
(S/('weights_control_7b.json' if CONTROL else 'weights_base_7b.json')).write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n')
