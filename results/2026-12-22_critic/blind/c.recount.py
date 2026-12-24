import csv, math, numpy as np
from collections import defaultdict
rows=list(csv.DictReader(open('windows.csv')))
D=defaultdict(lambda: np.full((2,32),np.nan)); fam={}; dup=0; seen=set()
for r in rows:
    k=(r['model'],r['language'],int(r['levels'])); w=int(r['window'])
    dup+=(k,w) in seen; seen.add((k,w)); fam[r['model']]=r['family']
    D[k][:,w]=float(r['n']),float(r['kl'])
A=np.array([D[k] for k in D])
print('rows',len(rows),'curve points',len(D),'dups',dup,'missing/nonfinite',(~np.isfinite(A)).sum(),'kl<=0',(A[:,1]<=0).sum(),'n<=0',(A[:,0]<=0).sum())
langs=sorted({k[1] for k in D}); L7=[l for l in langs if l!='eng']; models=sorted(fam,key=lambda m:(fam[m],m)); fams=sorted(set(fam.values()))
LV={}
for m in models:
    s={l:tuple(sorted(k[2] for k in D if k[0]==m and k[1]==l)) for l in langs}
    if len(set(s.values()))>1: print('LEVELS DIFFER',m,s)
    LV[m]=s
    print(fam[m],m,s['eng'])
    for l in langs:
        if any((D[m,l,a][0]!=D[m,l,s[l][0]][0]).any() for a in s[l]): print('n varies with levels',m,l)
        t=[D[m,l,a][1].sum() for a in s[l]]
        if any(b>=a for a,b in zip(t,t[1:])): print('NONMONOTONE',m,l,t)
def solve(x,Y,t):
    # Y: B x K, t: B. rightmost crossing; otherwise extension of an end segment
    B,K=Y.shape; b=np.full(B,np.nan); flag=np.zeros(B,int)
    for i in range(K-1):   # later segments overwrite => rightmost
        a,c=Y[:,i],Y[:,i+1]
        ok=(np.minimum(a,c)<=t)&(t<=np.maximum(a,c))&(a!=c)
        b[ok]=(x[i]+(x[i+1]-x[i])*(t-a)[ok]/(c-a)[ok])
    out=np.isnan(b)
    right=out&(t<Y.min(1)); left=out&~right
    for q,i,f in((right,K-2,1),(left,0,-1)):
        a,c=Y[:,i],Y[:,i+1]; b[q]=(x[i]+(x[i+1]-x[i])*(t-a)[q]/(c-a)[q]); flag[q]=f
    return b,flag
def cells(W,pertok=False):
    # W: B x 32 weights -> B x models x 7
    R=np.zeros((len(W),len(models),7)); E=R.copy(); F=R.copy().astype(int)
    for i,m in enumerate(models):
        ne=W@D[m,'eng',16][0]; t=np.log(W@D[m,'eng',16][1])-(np.log(ne) if pertok else 0)
        for j,l in enumerate(L7):
            lv=LV[m][l]; n=W@D[m,l,lv[0]][0]
            Y=np.stack([np.log(W@D[m,l,a][1])-(np.log(n) if pertok else 0) for a in lv],1)
            b,F[:,i,j]=solve(np.log2(lv),Y,t); E[:,i,j]=b-4; R[:,i,j]=b-4-np.log(n/ne)/math.log(4)
    return R,E,F
def byfam(R): return np.stack([R[:,[i for i,m in enumerate(models) if fam[m]==f]].mean(1) for f in fams],1)
ci=lambda v:np.percentile(v,[2.5,97.5]).round(4)
R,E,F=cells(np.ones((1,32)))
f=byfam(R); print('langs',L7)
for i,m in enumerate(models): print(m,'REST',R[0,i].round(3),'mean',R[0,i].mean().round(3),'EXTRA',E[0,i].round(3),'ext',F[0,i])
print('per family',{a:round(float(v),3) for a,v in zip(fams,f[0].mean(1))})
print('REST',f.mean().round(4),'EXTRA',byfam(E).mean().round(4),'tokens part',byfam(E-R).mean().round(4))
print('extensions right',(F==1).sum(),'left',(F==-1).sum(),'of',F.size,'below zero',(R<0).sum(),[(models[i],L7[j],round(R[0,i,j],3)) for _,i,j in np.argwhere(R<0)])
print('plain mean over models',R.mean().round(4))
rng=np.random.default_rng(1); G=len(fams); B=20000
pick=rng.integers(G,size=(B,G))
w1=f[0][pick].mean(1); print('(i)',ci(w1.mean(1)))
W=rng.multinomial(32,np.ones(32)/32,size=B).astype(float)
Rb,_,Fb=cells(W); fb=byfam(Rb); w2=fb[np.arange(B)[:,None],pick].mean(1)
print('(ii)',ci(w2.mean(1)),'windows only',ci(fb.mean((1,2))),'nonfinite',(~np.isfinite(Rb)).sum(),'extension share in draws',(Fb!=0).mean().round(4))
for j,l in enumerate(L7): print(l,f[0,:,j].mean().round(4),'(i)',ci(w1[:,j]),'(ii)',ci(w2[:,j]),'EXTRA',byfam(E)[0,:,j].mean().round(4))
# sensitivities
ok=F[0]==0; print('without extended cells: ',np.mean([np.mean([R[0,i][ok[i]].mean() for i,m in enumerate(models) if fam[m]==g and ok[i].any()]) for g in fams if any(ok[i].any() for i,m in enumerate(models) if fam[m]==g)]).round(4))
P,_,Fp=cells(np.ones((1,32)),True); print('NOT asked, per-token loss, extra minus tokens',byfam(P).mean().round(4))
for name,S in(('grid 8,16,23,32',{8,16,23,32}),('grid 8,11,16,23,32,64',{8,11,16,23,32,64})):
    old={m:dict(LV[m]) for m in LV}
    for m in LV:
        for l in langs: LV[m][l]=tuple(a for a in LV[m][l] if a in S)
    r,_,f_=cells(np.ones((1,32))); print('SENS',name,byfam(r).mean().round(4),'ext',(f_!=0).sum(),'below zero',(r<0).sum()); LV.update(old)
