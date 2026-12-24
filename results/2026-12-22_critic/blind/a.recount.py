import csv, math, collections
import numpy as np
raw=collections.defaultdict(dict); fam={}; bad=dup=0; nt=collections.defaultdict(set)
for r in csv.DictReader(open('windows.csv')):
    k=(r['model'],r['language'],int(r['levels'])); w=int(r['window'])
    try: n=float(r['n']); v=float(r['kl'])
    except ValueError: bad+=1; continue
    if not(math.isfinite(n) and math.isfinite(v) and n>0 and v>0): bad+=1; print('BAD',r)
    if w in raw[k]: dup+=1
    raw[k][w]=(n,v); nt[(r['model'],r['language'],w)].add(n)
    if fam.setdefault(r['model'],r['family'])!=r['family']: print('family clash',r)
models=sorted(fam); langs=sorted({k[1] for k in raw}); L7=[l for l in langs if l!='eng']
print('bad',bad,'dup',dup,'curves pts',len(raw),'not 0..31:',[k for k in raw if set(raw[k])!=set(range(32))])
print('n differs between levels:',sum(len(s)>1 for s in nt.values()))
print('langs',langs,'families',len(set(fam.values())),'models',len(models))
lev={}
for m in models:
    s={l:tuple(sorted(k[2] for k in raw if k[:2]==(m,l))) for l in langs}
    if len(set(s.values()))>1: print('uneven levels',m,s)
    lev[m]=s['eng']; print(' ',fam[m],m,lev[m])
def curve(m,l,norm,skip=()):
    out=[]
    for L in sorted(k[2] for k in raw if k[:2]==(m,l)):
        if L in skip: continue
        a=np.array([raw[m,l,L][w] for w in range(32)])
        out.append((math.log2(L),math.log(a[:,1].sum()/(a[:,0].sum() if norm else 1))))
    return out
def cross(c,t,which=max):
    hits=[]
    for (x0,y0),(x1,y1) in zip(c,c[1:]):
        if min(y0,y1)<=t<=max(y0,y1) and y0!=y1: hits.append(x0+(t-y0)*(x1-x0)/(y1-y0))
    if hits: return which(hits),'in',len({round(h,9) for h in hits})
    (x0,y0),(x1,y1)=(c[-2:] if t<min(y for _,y in c) else c[:2])
    return x0+(t-y0)*(x1-x0)/(y1-y0),('right' if t<min(y for _,y in c) else 'left'),1
for m in models:
    for l in langs:
        c=curve(m,l,0)
        for a,b in zip(c,c[1:]):
            if b[1]>=a[1]: print('NON-MONOTONE',m,l,a,b)
rng=np.random.default_rng(12345)
def run(norm,which=max,name='',verbose=False):
    X=np.zeros((len(models),7)); ext=[]; multi=[]
    for i,m in enumerate(models):
        ce=dict(curve(m,'eng',norm))
        t=ce[4.0]
        for j,l in enumerate(L7):
            c=curve(m,l,norm); b,s,h=cross(c,t,which); X[i,j]=b-4
            if s!='in': ext.append((m,l,s,round(b-4,3),'end x=%.3f'%c[-1][0]))
            if h>1: multi.append((m,l,h))
    fs=sorted(set(fam.values())); F=np.array([X[[k for k,m in enumerate(models) if fam[m]==f]].mean(0) for f in fs])
    fm=F.mean(1); bs=fm[rng.integers(0,len(fs),(100000,len(fs)))].mean(1)
    print('\n##',name,'%.4f [%.4f, %.4f]'%(fm.mean(),*np.percentile(bs,[2.5,97.5])),'cells<0',(X<0).sum(),'of',X.size,'extrap',len(ext),'multi',multi)
    print(' per language',{l:round(v,3) for l,v in zip(L7,F.mean(0))})
    print(' plain model mean %.4f'%X.mean())
    if verbose:
        for e in ext: print('  ext',e)
        print(' negative',[(models[i],L7[j],round(X[i,j],3)) for i,j in zip(*np.where(X<0))])
        print(' families',{f:round(v,3) for f,v in zip(fs,fm)})
        print(' LOFO range',min((fm.sum()-v)/(len(fs)-1) for v in fm),max((fm.sum()-v)/(len(fs)-1) for v in fm))
        for i,m in enumerate(models): print('  ',m,np.round(X[i],3))
    return X,ext
X,ext=run(0,name='MAIN sum',verbose=True)
run(0,min,name='smallest crossing')
run(1,name='per token (NOT the definition; contrast)')
# extrapolated cells excluded
e={(a[0],a[1]) for a in ext}
Y=X.copy()
for i,m in enumerate(models):
    for j,l in enumerate(L7):
        if (m,l) in e: Y[i,j]=np.nan
if e:
    print('\nexcluding extrapolated cells',np.mean([np.mean([np.nanmean(Y[i]) for i,m in enumerate(models) if fam[m]==f and not np.isnan(Y[i]).all()]) for f in sorted(set(fam.values())) if any(not np.isnan(Y[i]).all() for i,m in enumerate(models) if fam[m]==f)]))
