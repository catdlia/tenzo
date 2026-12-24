import csv, math, numpy as np
D={};Q={}
fam={}
for r in csv.DictReader(open('windows.csv')):
    k=(r['model'],r['language'],int(r['levels'])); fam[r['model']]=r['family']
    d=D.setdefault(k,{}); w=int(r['window']); assert w not in d; d[w]=(float(r['n']),float(r['kl']))
for r in csv.DictReader(open('q4.csv')):
    d=Q.setdefault((r['model'],r['language']),{}); w=int(r['window']); assert w not in d; d[w]=(float(r['n']),float(r['kl']))
M=sorted({k[0] for k in D}); LG=sorted({k[1] for k in D}-{'eng'}); ALL=['eng']+LG
print(M,ALL,fam, 'q4 models same',M==sorted({k[0] for k in Q}))
W=set(range(32))
print('bad window sets',[k for X in(D,Q) for k in X if set(X[k])!=W])
arr=lambda d:np.array([d[i] for i in range(32)]).T
LV={m:sorted({k[2] for k in D if k[0]==m}) for m in M}; print(LV)
print('missing cells',[(m,l,L) for m in M for l in ALL for L in LV[m] if (m,l,L) not in D],[(m,l) for m in M for l in ALL if (m,l) not in Q])
N={};K={};QN={};QK={}
for m in M:
    A=np.array([[arr(D[m,l,L]) for L in LV[m]] for l in ALL]); N[m]=A[:,:,0];K[m]=A[:,:,1]
    B=np.array([arr(Q[m,l]) for l in ALL]); QN[m]=B[:,0];QK[m]=B[:,1]
    assert np.isfinite(A).all() and np.isfinite(B).all()
    print(m,'min kl',A[:,:,1].min(),B[:,1].min(),'n const over levels',(N[m]==N[m][:,:1]).all(),'n same in q4',(N[m][:,0]==QN[m]).all())
    y=np.log(K[m].sum(2)/N[m].sum(2)); 
    for i,l in enumerate(ALL):
        if (np.diff(y[i])>=0).any(): print('  NONMONOTONE',l,y[i].round(3))
def bstar(x,y,t):
    """returns b, flag(-1 below range,+1 above,0 inside)"""
    d=y-t
    for j in range(len(x)-2,-1,-1):
        if d[j+1]==0: return x[j+1],0
        if d[j]*d[j+1]<=0: return x[j]+d[j]/(d[j]-d[j+1])*(x[j+1]-x[j]),0
    a,b,f=(-2,-1,1) if d[-1]>0 else (0,1,-1)
    s=(d[b]-d[a])/(x[b]-x[a])
    return (x[a]-d[a]/s if s<0 else np.inf*f),f
def rk(v):
    v=np.asarray(v); return np.array([(v<a).sum()+((v==a).sum()+1)/2 for a in v])
def pear(a,b):
    if np.std(a)==0 or np.std(b)==0: return np.nan
    return np.corrcoef(a,b)[0,1]
def model(m,wc,wg,clip=True,tok=True):
    x=np.log2(LV[m]); n=N[m]@wc if tok else 1.; y=np.log(K[m]@wc/n)
    t=y[0,LV[m].index(16)]
    R=[bstar(x,y[i],t) for i in range(1,8)]
    c=np.array([r[0]-4 for r in R]); lq=QK[m]@wg/(QN[m]@wg if tok else 1.); g=.5*np.log2(lq[1:]/lq[0])
    if clip: return g.clip(-1,2),c.clip(-1,2),[r[1] for r in R],g,c
    return g,c,[r[1] for r in R],g,c
o=np.ones(32)
P=[];S=[];tot=0
for m in M:
    g,c,f,g0,c0=model(m,o,o); tot+=np.count_nonzero(f)
    P.append(pear(g,c));S.append(pear(rk(g),rk(c)))
    print(m,'r %.4f rho %.4f'%(P[-1],S[-1]),'outside',[(l,q) for l,q in zip(LG,f) if q],'clipped g',(g!=g0).sum(),'c',(c!=c0).sum())
    print('   ',' '.join(LG),'\n    g',g0.round(3),'\n    c',c0.round(3))
print('MEAN r %.4f  mean rho %.4f  outside %d/42'%(np.mean(P),np.mean(S),tot))
print('unclipped mean r %.4f'%np.mean([pear(*model(m,o,o,clip=False)[:2]) for m in M]))
print('total-loss (no /n) mean r %.4f'%np.mean([pear(*model(m,o,o,tok=False)[:2]) for m in M]))
G=np.concatenate([model(m,o,o)[0] for m in M]);C=np.concatenate([model(m,o,o)[1] for m in M]);print('pooled r %.4f'%pear(G,C))
e=(np.arange(32)%2==0)*1.; h=1-e
s1=[pear(*model(m,h,e)[:2]) for m in M]; s2=[pear(*model(m,e,h)[:2]) for m in M]
print('split g-even/c-odd',np.round(s1,4),'%.4f'%np.mean(s1));print('split g-odd/c-even',np.round(s2,4),'%.4f'%np.mean(s2));print('SPLIT MEAN %.4f'%np.mean(s1+s2))
rng=np.random.default_rng(1);B=5000
R=np.empty((B,6));T=np.empty((B,6));out=0
for b in range(B):
    w=np.bincount(rng.integers(0,32,32),minlength=32).astype(float)
    for j,m in enumerate(M):
        g,c,f,_,_=model(m,w,w); R[b,j]=pear(g,c);T[b,j]=pear(rk(g),rk(c));out+=np.count_nonzero(f)
print('boot nan',np.isnan(R).sum(),'outside share',out/B/42)
ix=rng.integers(0,6,(B,6));q=lambda v:np.nanpercentile(v,[2.5,97.5]).round(4)
print('CI windows+models',q(np.take_along_axis(R,ix,1).mean(1)),'rho',q(np.take_along_axis(T,ix,1).mean(1)))
print('CI windows only',q(R.mean(1)),'models only',q(np.array(P)[ix].mean(1)))
for j,m in enumerate(M): print('  ',m,q(R[:,j]))
