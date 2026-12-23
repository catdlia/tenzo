"""Second check of one D-A7 run on the laptop: gates, pinned revisions, groups against the merged file. Prints no KL by language.
Needs scripts/bits_measure.py of the bits branch: git show 2bc5b36:scripts/bits_measure.py > BM;  check_gguf_run.py MODEL BM"""
import csv,os,json,sys,re
m=sys.argv[1]; D=os.path.expanduser(f'~/tenzo-refs/bits-raw/_colab_gguf/{m}.cuda/')
g=json.load(open(D+'meta.json')); G=g['gates']; T=json.load(open(os.path.expanduser('~/tenzo-refs/bits-raw/_colab_gguf/salamandra-2b.cuda/meta.json')))
row=re.search(rf'"{re.escape(m)}": *\("([^"]+)", *"([^"]+)"',open(sys.argv[2]).read())
print(m,'pass',G['pass'],'self',G['self_kl_per_token'],'numpy',G.get('numpy_kl_window0_relative'),'out of order',G['neighbours_out_of_order'],'max nll %.6f'%max(map(abs,G['nll_against_hf'].values())),g['seconds'],'groups',g['groups'])
print('repo+revision same as pinned:',row and row.groups()==(g['repo'],g['revision']),'| llama commit same as salamandra and pinned:',g['llama_commit']==T['llama_commit'],g['llama_commit'][:8])
bad=0;n=0
for x in 'eng ukr deu pol ces bul tur ell'.split():
    w={(r['scheme'],r['window']):float(r['kl_sum']) for r in csv.DictReader(open(D+f'ntrexgguf_{x}.csv'))}
    n+=sum(1 for k in w if k[0]=='Q8_0')
    for q in range(g['groups']):
        for r in csv.DictReader(l for l in open(D+f'g{q}/ntrexgguf_{x}.csv') if not l.startswith('#')):
            v=w.get((r['scheme'],r['window'])); bad+= v is None or abs(v-float(r['kl_sum']))>1e-9*max(1,abs(v))
print('Q8_0 windows',n,'rows differing between groups and merged file',bad)
