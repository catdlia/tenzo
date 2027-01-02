"""D-A22: batched against single scoring on a model outside the verdict (Qwen2.5-0.5B, Polish Global-MMLU, CPU, fp32, 32 questions, batch 8).
Needs the code of agent2/2026-12-25-ds dbd4d5dd. Usage: python3 -B batch_check.py REPO_COPY MODEL_DIR pl.test.parquet"""
import sys,collections,time,numpy as np,pyarrow.parquet as pq
R=sys.argv[1];sys.path[:0]=[R+'/scripts',R+'/python']
import bits_da22_mmlu as M
from tokenizers import Tokenizer
d=sys.argv[2]
t=Tokenizer.from_file(d+'/tokenizer.json');q=pq.read_table(sys.argv[3]).slice(0,2500).to_pylist()
g=collections.defaultdict(list)
for r in q:
  i=t.encode(M.format_prompt(r)).ids
  if 50<=len(i)<=110: g[len(i)].append(i)
S=[(L,v[:8]) for L,v in sorted(g.items(),key=lambda x:-len(x[1])) if len(v)>=8][:4]
ans={c:t.encode('x:'+' '+c).ids[-1] for c in 'ABCD'}
r=M.MMLURunner(M.init_model(d,None,'cpu','fp32',6),t,ans);T=time.time();o={}
for s in('fp','u8'):
  b=np.concatenate([r.score_batch(v,s) for _,v in S]);a=np.concatenate([r.score_batch([x],s) for _,v in S for x in v]);o[s]=a
  e=np.abs(a-b).max(1);print(s,'n',len(a),'batch vs single |dlogp| median %.1e p95 %.1e max %.1e'%(np.median(e),np.quantile(e,.95),e.max()),'answers differ',(a.argmax(1)!=b.argmax(1)).sum(),'| compression median %.3f, answers changed %d'%(np.median(np.abs(a-o['fp']).max(1)),(a.argmax(1)!=o['fp'].argmax(1)).sum()),'%.0fs'%(time.time()-T),flush=True)
