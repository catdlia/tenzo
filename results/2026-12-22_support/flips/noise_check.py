"""D-A22: is the batch-vs-single gap under compression rounding noise? One question at a time, embeddings multiplied by 1 + e*N(0,1), e = 1e-6, against the
untouched single run and against a batch of 8. Model outside the verdict (Qwen2.5-0.5B, CPU, fp32, 16 questions, the two commonest lengths).
Needs the code of agent2/2026-12-25-ds ac83fb95. Usage: python3 -B noise_check.py REPO_COPY MODEL_DIR pl.test.parquet"""
import sys,collections,time,numpy as np,torch,pyarrow.parquet as pq
R=sys.argv[1];sys.path[:0]=[R+'/scripts',R+'/python']
import bits_da22_mmlu as M
from tokenizers import Tokenizer
d=sys.argv[2]
t=Tokenizer.from_file(d+'/tokenizer.json');q=pq.read_table(sys.argv[3]).slice(0,2500).to_pylist()
g=collections.defaultdict(list)
for r in q:
  i=t.encode(M.format_prompt(r)).ids
  if 50<=len(i)<=110: g[len(i)].append(i)
S=[v[:8] for L,v in sorted(g.items(),key=lambda x:-len(x[1])) if len(v)>=8][:2]
ans={c:t.encode('x:'+' '+c).ids[-1] for c in 'ABCD'}
r=M.MMLURunner(M.init_model(d,None,'cpu','fp32',6),t,ans);T=time.time()
E=[0.0];G=torch.Generator().manual_seed(0)
r.r.inner.get_input_embeddings().register_forward_hook(lambda m,i,o:o*(1+E[0]*torch.randn(o.shape,generator=G)) if E[0] else o)
one=lambda s:np.concatenate([r.score_batch([x],s) for v in S for x in v])
fp=one('fp')
for s in('fp','u16','u8'):
  a=fp if s=='fp' else one(s);b=np.concatenate([r.score_batch(v,s) for v in S]);E[0]=1e-6;c=one(s);E[0]=0.0
  f=lambda x,y:'%.2e (%d answers)'%(np.median(np.abs(x-y).max(1)),(x.argmax(1)!=y.argmax(1)).sum())
  print(s,'n',len(a),'| batch vs single',f(b,a),'| noise vs single',f(c,a),'| from uncompressed: single',f(a,fp),'batch',f(b,fp),'noise',f(c,fp),'%.0fs'%(time.time()-T),flush=True)
