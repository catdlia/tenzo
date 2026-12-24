import csv, math, collections as C, os
import numpy as np
rows=list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'windows.csv'))))
D=C.defaultdict(dict); fam={}; dup=bad=0
for r in rows:
    k=(r['model'],r['language'],int(r['levels'])); w=int(r['window'])
    n=float(r['n']); q=float(r['kl'])
    if w in D[k]: dup+=1
    if not(math.isfinite(n) and math.isfinite(q) and n>0 and q>0): bad+=1; print('bad',r)
    assert fam.setdefault(r['model'],r['family'])==r['family']
    D[k][w]=(n,q)
M=sorted(fam,key=lambda m:(fam[m],m)); G=sorted({k[1] for k in D}); X=[g for g in G if g!='eng']
F=sorted(set(fam.values())); LV={(m,g):sorted({k[2] for k in D if k[:2]==(m,g)}) for m in M for g in G}; D=dict(D)
print('rows',len(rows),'models',len(M),'families',len(F),'langs',G,'dup',dup,'bad',bad)
print('cells not 0..31:',[k for k in D if sorted(D[k])!=list(range(32))])
nd=[(m,g,l) for m in M for g in G for l in LV[m,g] if any(D[m,g,l][w][0]!=D[m,g,LV[m,g][0]][w][0] for w in range(32))]
print('n depends on levels:',nd)
N={(m,g):sum(v[0] for v in D[m,g,LV[m,g][0]].values()) for m in M for g in G}
S={k:sum(v[1] for v in D[k].values()) for k in D}
Y=lambda m,g,l: math.log(S[m,g,l])
print('non-monotone summed:',[(m,g,a,b,round(S[m,g,b]/S[m,g,a],3)) for m in M for g in G for a,b in zip(LV[m,g],LV[m,g][1:]) if S[m,g,b]>=S[m,g,a]])
wp=[(D[m,g,a][w][1]<=D[m,g,b][w][1]) for m in M for g in G for a,b in zip(LV[m,g],LV[m,g][1:]) for w in range(32)]
print('window-level non-monotone steps',sum(wp),'of',len(wp))
def fm(v): return np.array([np.mean([v[m] for m in M if fam[m]==f]) for f in F])
rng=np.random.default_rng(1); IDX=rng.integers(0,len(F),(100000,len(F)))
def rep(name,v):
    a=fm(v); q=np.percentile(a[IDX].mean(1),[2.5,97.5])
    print(f'{name:58s} {a.mean():.4f} [{q[0]:.4f}, {q[1]:.4f}]  models mean {np.mean(list(v.values())):.4f}'); return a
LT={(m,g):math.log(N[m,g]/N[m,'eng']) for m in M for g in X}
tok={m:np.mean([LT[m,g] for g in X]) for m in M}
a=rep('PRIMARY token part, base 4',{m:tok[m]/math.log(4) for m in M})
print(dict(zip(F,a.round(3))))
for g in X: rep('  '+g,{m:LT[m,g]/math.log(4) for m in M})
rep('alt: log4 of mean ratio over langs',{m:math.log(np.mean([math.exp(LT[m,g]) for g in X]),4) for m in M})
rep('alt: mean over windows of log ratio',{m:np.mean([math.log(D[m,g,LV[m,g][0]][w][0]/D[m,'eng',LV[m,'eng'][0]][w][0],4) for g in X for w in range(32)]) for m in M})
ext=[];E={}
def slope(m,g,a,b): return (Y(m,g,b)-Y(m,g,a))/(math.log2(b)-math.log2(a))
for m in M:
  assert 16 in LV[m,'eng']
  for g in X:
    L=LV[m,g]; x=[math.log2(l) for l in L]
    y=[Y(m,g,l) for l in L]; t=Y(m,'eng',16)
    c=[x[i]+(t-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]) for i in range(len(L)-1) if min(y[i:i+2])<=t<=max(y[i:i+2])]
    if c: b=max(c)
    else:
      i=len(L)-2 if t<min(y) else 0
      b=x[i]+(t-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i]); ext.append((m,g,round(b,3),L[-1] if i else L[0]))
    E[m,g]=b-4
print('extrapolated',len(ext),'of',len(E),ext)
eb={m:np.mean([E[m,g] for g in X]) for m in M}
rep('context: extra bits',eb); rep('context: extra minus token part base 4',{m:eb[m]-tok[m]/math.log(4) for m in M})
for lo,hi in ((8,32),(16,32)):
  miss=[(m,g) for m in M for g in G if lo not in LV[m,g] or hi not in LV[m,g]]; print(f'--- {lo}->{hi}; models lacking levels:',miss)
  if miss: continue
  for nm,gs in (('all 8 langs',G),('7 non-eng',X),('eng',['eng'])):
    s={m:-np.mean([slope(m,g,lo,hi) for g in gs]) for m in M}
    f={m:float(np.mean([math.exp(-slope(m,g,lo,hi)) for g in gs])) for m in M}
    rep(f'factor per bit (arith), {nm}',f); v=np.array(list(f.values()))
    print(f'     models: min {v.min():.3f} ({min(f,key=f.get)}) max {v.max():.3f} ({max(f,key=f.get)}) sd {v.std(ddof=1):.3f}; geometric family mean {math.exp(fm(s).mean()):.3f}')
    rep(f'token part, own factor, {nm}',{m:tok[m]/s[m] for m in M})
  rep('token part, own factor per language',{m:np.mean([LT[m,g]/-slope(m,g,lo,hi) for g in X]) for m in M})
print('levels sets',C.Counter(tuple(v) for v in LV.values()))
for m in M: print(f'{fam[m]:12s} {m:28s} Leng={LV[m,'eng']} tok4={tok[m]/math.log(4):.3f} extra={eb.get(m,float("nan")):.3f}')
for lo,hi in ((8,16),(16,32),(8,32)):
  for g in G: print(lo,hi,g,round(fm({m:math.exp(-slope(m,g,lo,hi)) for m in M}).mean(),3))
