import csv, sys, re, numpy as np
from collections import defaultdict, Counter
R=20000
def load(f):
    D=defaultdict(dict); dup=bad=0; combos=Counter()
    for r in csv.DictReader(open(f)):
        combos[(r['corpus'],r['variant'],r['partner'],r['scheme'])]+=1
        n,k=float(r['n']),float(r['kl'])
        if not(np.isfinite(n) and np.isfinite(k) and n>0): bad+=1
        key=(r['corpus'],r['variant'],r['partner'],r['lang'],r['scheme']); w=int(r['window'])
        if w in D[key]: dup+=1
        D[key][w]=(n,k)
    print(f,'dup',dup,'bad',bad)
    print(' variants/partners',sorted({c[:3] for c in combos}),'\n schemes',sorted({c[3] for c in combos}))
    return D
data={m:load(f'windows_{m}.csv') for m in 'XY'}
rng=np.random.default_rng(12345)
W=np.vstack([np.ones(32),rng.multinomial(32,np.ones(32)/32,size=R)])
def cross(x,Y,t):
    """largest crossing, Y (draws,levels); returns b, code 0 inside,1 right-ext,-1 left-ext,2 nan"""
    nd=len(Y); b=np.full(nd,np.nan); code=np.full(nd,2)
    d=Y-t[:,None]
    for j in range(len(x)-1):           # later segments overwrite: largest x
        a,c=d[:,j],d[:,j+1]; h=(a*c<=0)&(a!=c)
        b[h]=x[j]+(x[j+1]-x[j])*(a[h]/(a[h]-c[h])); code[h]=0
    o=code==2; hi=o&(d[:,-1]>0); lo=o&(d[:,-1]<0)
    for m,j,cd in((hi,len(x)-2,1),(lo,0,-1)):
        a,c=d[m,j],d[m,j+1]; b[m]=x[j]+(x[j+1]-x[j])*a/(a-c); code[m]=cd
    return b,code
def run(corpus,mode='token',skip=(),w=W,quiet=False):
    E={}
    for m in 'XY':
        D=data[m]; langs=sorted({k[3] for k in D if k[:3]==(corpus,'a','')})
        C={}
        for l in langs:
            Ls=sorted(int(k[4][1:]) for k in D if k[:4]==(corpus,'a','',l) and re.fullmatch(r'u\d+',k[4]))
            Ls=[L for L in Ls if L not in skip]
            for L in Ls: assert sorted(D[(corpus,'a','',l,f'u{L}')])==list(range(32)),(m,l,L)
            A=np.array([[D[(corpus,'a','',l,f'u{L}')][i] for i in range(32)] for L in Ls])
            assert (A[:,:,0]==A[0,:,0]).all() and (A[:,:,1]>0).all()
            K=w@A[:,:,1].T; N=w@A[0,:,0]
            Y=np.log(K/N[:,None]) if mode=='token' else np.log(K)
            C[l]=(np.log2(Ls),Y,Ls)
        x,Y,Ls=C['eng']; t=Y[:,Ls.index(16)]
        for l in langs:
            x,Y,Ls=C[l]; b,c=cross(x,Y,t); E[m,l]=b-4
            if not quiet and mode=='token' and l in('eng','ukr','bul'):
                print(' ',m,l,'levels',Ls,'loss/tok',np.round(np.exp(Y[0]),4),'monotone',bool((np.diff(Y[0])<0).all()),
                  'nonmono draws',int((np.diff(Y[1:],axis=1)>=0).any(1).sum()),'point code',c[0],'boot codes',dict(Counter(c[1:].tolist())))
        if not quiet and mode=='token': print('  all langs nonmonotone:',[l for l in langs if (np.diff(C[l][1][0])>=0).any()],'of',len(langs))
    U=E['Y','ukr']-E['X','ukr']; B=E['X','bul']-E['Y','bul']
    return E,U,B,(U+B)/2
def show(n,v): 
    q=np.percentile(v[1:],[2.5,97.5]); print(f'   {n:18s}{v[0]:.4f} [{q[0]:.4f}, {q[1]:.4f}]  P(<=0)={np.mean(v[1:]<=0):.4f} nan={np.isnan(v).sum()}')
for corpus in('ntrex','wmt24pp'):
  for mode in('token','window-sum'):
    print('=====',corpus,mode); E,U,B,M=run(corpus,mode)
    for m in 'XY':
        for l in('ukr','bul'): show(f'EXTRA {l} {m}',E[m,l])
    for n,v in(('U',U),('B',B),('M',M)): show(n,v)
