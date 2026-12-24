"""Third sibling pair: how much of the effect is the taught language getting cheaper than in the base, in two measures side by side.
raw: half log2 of KL at 4 bits; anchored: bits against English of the same model. Prints the table."""
import csv,pathlib,numpy as np
S=str(pathlib.Path(__file__).resolve().parents[1]/'results/2026-12-22_support')+'/'; G=[8,11,16,23,32,64]; b=np.log2(G); M=('mistral-7b','bielik-7b','leolm-7b')
def cache(m,co):
    T={}
    for r in csv.DictReader(open(S+f'data/{m}.legacy32/windows.csv')):
        if r['corpus']==co and r['variant']=='a' and r['scheme'][0]=='u' and int(r['scheme'][1:]) in G and r['lang'] in('eng','pol','deu'):
            T.setdefault(r['lang'],np.zeros((7,32)))[G.index(int(r['scheme'][1:])),int(r['window'])]=float(r['kl']); T[r['lang']][6,int(r['window'])]=int(r['n'])
    return T
def wts(m,_):
    T={}
    for x in('eng','pol','deu'):
        T[x]=np.zeros((7,32))
        for r in csv.DictReader(open(S+f'wq_siblings/{m}.legacy32/ntrexwq_{x}.csv')): T[x][G.index(int(r['scheme'][1:])),int(r['window'])]=float(r['kl_sum']); T[x][6,int(r['window'])]=int(r['n'])
    return T
def run(D,w):
    y={(m,x):np.log(D[m][x][:6][:,w].sum(1)/D[m][x][6,w].sum()) for m in M for x in('eng','pol','deu')}
    def ex(m,x):
        v,t=y[m,x],y[m,'eng'][2]
        if t<v[-1]: q=b[-1]+(t-v[-1])*(b[-1]-b[-2])/(v[-1]-v[-2])
        elif t>v[0]: q=b[0]+(t-v[0])*(b[1]-b[0])/(v[1]-v[0])
        else: q=np.interp(-t,-v,b)
        return np.clip(q-4,-1,2)
    raw=lambda m,x:y[m,x][2]/2/np.log(2)
    o=[]
    for f in(raw,ex):
        c=(f(M[0],'pol')-f(M[1],'pol')+f(M[0],'deu')-f(M[2],'deu'))/2; d=(f(M[2],'pol')-f(M[0],'pol')+f(M[1],'deu')-f(M[0],'deu'))/2; o+=[c,d,c/(c+d)]
    return o+[raw(M[1],'eng')-raw(M[0],'eng')]
for n,g,co in(('cache ntrex',cache,'ntrex'),('cache wmt',cache,'wmt24pp'),('weights ntrex',wts,'')):
    D={m:g(m,co) for m in M}; rng=np.random.default_rng(3); p=run(D,np.arange(32)); Z=np.array([run(D,rng.integers(0,32,32)) for _ in range(3000)])
    print(n); [print(f'   {k:28}{p[i]:+.2f} [{np.percentile(Z[:,i],2.5):+.2f}, {np.percentile(Z[:,i],97.5):+.2f}]') for i,k in enumerate(['raw cheaper','raw dearer','raw share','anchored cheaper','anchored dearer','anchored share','English Bielik-base raw'])]
