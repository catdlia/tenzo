"""Loss on the real text (nq - nfp, nats per token) for the three sibling pairs, cache at 4 and 3 bits. Description after the data; prints the table.
mean > 0: the taught language loses less than the same language in the sibling. placebo: the largest half-difference between two untaught languages."""
import csv,glob,itertools,pathlib,numpy as np
B=str(pathlib.Path(__file__).resolve().parents[1]/'results/2026-12-22_')
def load(m):
    p,=glob.glob(f'{B}*/data/{m}.legacy32/windows.csv'); T={}
    for r in csv.DictReader(open(p)):
        if r['variant']=='a' and r['scheme'] in('u16','u8'):
            T.setdefault((r['corpus'],r['scheme'],r['lang']),{})[int(r['window'])]=(int(r['n']),float(r['nq'])-float(r['nfp']))
    return {k:np.array([v[i] for i in sorted(v)]).T for k,v in T.items()}
rng=np.random.default_rng(99); W=np.vstack([np.ones(32),rng.multinomial(32,[1/32]*32,10000)])
c=lambda z:f'{z[0]:+.4f} [{np.percentile(z[1:],2.5):+.4f}, {np.percentile(z[1:],97.5):+.4f}]'
for tag,a,b,la,lb in(('4B','mamaylm-4b','bggpt-4b','ukr','bul'),('9B','mamaylm-9b','bggpt-9b','ukr','bul'),('7B','bielik-7b','leolm-7b','pol','deu')):
    A,D=load(a),load(b)
    for s in('u16','u8'):
        for co in('ntrex','wmt24pp'):
            L=sorted({k[2] for k in A if k[0]==co and k[1]==s}&{k[2] for k in D if k[0]==co and k[1]==s})
            d={}
            for x in L:
                p,q=A[co,s,x],D[co,s,x]; assert p.shape==(2,32) and (p[0]==q[0]).all(),(tag,co,x)
                d[x]=(W@q[1]-W@p[1])/(W@p[0])       # >0: a loses less than b
            U=[x for x in L if x not in(la,lb,'eng')]; pl=max((abs(d[x][0]-d[y][0])/2,x+'-'+y) for x,y in itertools.combinations(U,2))
            m=(d[la]-d[lb])/2
            print(tag,s,co,'mean',c(m),'|',la,c(d[la]),'|',lb,c(-d[lb]),'| placebo %.4f %s'%pl, 'EFFECT>PL' if m[0]>pl[0] else '')
