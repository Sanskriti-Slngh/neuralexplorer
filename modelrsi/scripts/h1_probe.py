"""Inference only, exploratory (not preregistered). Is the RULE still in the adapter once the answer format is supplied?
(a) 4-way choice: total log-probability of the right working vs the same problem worked with 3 wrong rules, identical format.
(b) generation started with a rule-free opening of the first line. Adapters: base (never trained), when learned (c_i), end of stream (c_6),
other: the final adapters of the two other streams, which had the same amount and kinds of training but never saw this rule (choice only)."""
import sys,json,random,copy,collections,statistics as st,time,re
from mrsi import tasks as T
D,OUT='../results/modelrsi/h1','../results/modelrsi/h1_probe'
def foils(c,k,rng,n=3):
    out=[]
    while len(out)<n:
        f=copy.copy(c); r=copy.deepcopy(c.rule)
        if k=='ops': r['ops']=[[rng.randint(1,5),rng.randint(1,5),rng.randint(0,6)] for _ in r['ops']]
        elif k in('pipe','kit'):
            p=r['prims'][:]; rng.shuffle(p)
            if p==r['prims']: continue
            r['prims']=p
        else: r=c.sample_rule(rng)
        if r==c.rule: continue
        f.rule=r; out.append(f)
    return out
def items(c,k,seed,n=16):
    """-> list of (prompt, right target, [3 wrong targets], opening)"""
    tr,_,_=T.make_data(c,seed,64,24,24); ban={e.prompt for e in tr}; res=[]; j=0; rng=random.Random(f'probe/{seed}/{k}')
    while len(res)<n and j<4000:
        j+=1; e=c.sample(random.Random(f'q{j}'))
        if e.prompt in ban: continue
        F=[]
        for f in foils(c,k,rng,12):
            if k=='kit':   # same prompt, wrong functions called
                m={f.names[i]:c.names[c.rule['prims'].index(p)] for i,p in enumerate(f.rule['prims'])}
                F.append(re.sub(r'\.(\w+)\(',lambda x:'.'+m[x[1]]+'(',e.target)); continue
            g=f.sample(random.Random(f'q{j}')); assert g.prompt==e.prompt,(k,g.prompt,e.prompt); F.append(g.target)
        F=[x for x in dict.fromkeys(F) if x!=e.target][:3]
        if len(F)<3: continue
        op=e.target[:e.target.index('.',e.target.index('xs = '))+1] if k=='kit' else e.target[:e.target.index('[')+1] if k=='graph' else e.target[:e.target.index(':')+1]
        ban.add(e.prompt); res.append((e,F,op))
    return res
S=[json.loads(l) for l in open(f'{D}/stream.jsonl')]
jobs=[]
for s in S:
    for i,c0 in enumerate(s['concepts'][:-1]):
        c=T.make_concept(c0['family'],'train',c0['concept_seed'],c0['kind']); jobs.append((s['seed'],i,c0['kind'],c,items(c,c0['kind'],s['seed'])))
if '--check' in sys.argv:
    print('concepts',len(jobs),'items',collections.Counter(len(j[4]) for j in jobs)); seen=set()
    for _,_,k,c,it in jobs:
        if k not in seen: seen.add(k); print(k,'|',repr(it[0][0].target[:90]),'| wrong rule:',repr(it[0][1][0][:90]),'| opening',repr(it[0][2]))
    sys.exit()
import mlx.core as mx; from mlx.utils import tree_unflatten; from mrsi.model import Reasoner
R=Reasoner(); t0=time.time(); import os
out=json.load(open(f'{OUT}/answers.json')) if os.path.exists(f'{OUT}/answers.json') else []; have={(o['seed'],o['c'],o['when']) for o in out}
def lp(pairs):
    r=[None]*len(pairs); o=sorted(range(len(pairs)),key=lambda i:len(pairs[i][0])+len(pairs[i][1]))
    for a in range(0,len(o),16):
        x=o[a:a+16]; b=R.collate([(R.tok.encode(pairs[i][0]),R.tok.encode(pairs[i][1],add_special_tokens=False)+[R.eos]) for i in x]); v=(-R._token_ce(*b).sum(1)).tolist()
        for i,y in zip(x,v): r[i]=y
    return r
for seed in(0,1,3):
    load=lambda c,seed=seed:R.set_adapter(tree_unflatten(list(mx.load(f'{D}/adapters/stream_s{seed}_lr0.001/c{c}.safetensors').items())))
    J=[j for j in jobs if j[0]==seed]
    for when in('base','learned','end',*(f'other{x}' for x in(0,1,3) if x!=seed)):
        if when.startswith('other'): load(6,int(when[5:]))
        if when=='base': R.reset(seed)
        if when=='end': load(6)
        for _,i,k,c,it in J:
            if (seed,i,when) in have: continue
            if when=='learned': load(i)
            L=lp([(e.prompt,t) for e,F,_ in it for t in [e.target]+F]); ch=[L[4*q]>max(L[4*q+1:4*q+4]) for q in range(len(it))]
            g=R.generate([e.prompt+o for e,_,o in it]) if when in('learned','end') else ['']*len(it); G=[o+x for (_,_,o),x in zip(it,g)]
            first=lambda t:t.strip().split('\n')[1 if k=='kit' else 0].strip()
            out.append(dict(seed=seed,c=i,kind=k,when=when,choice=ch,primed=[bool(c.verify(e,x)) for (e,_,_),x in zip(it,G)],line1=[len(x.strip().split('\n'))>1 and first(x)==first(e.target) for (e,_,_),x in zip(it,G)],gen=G))
            json.dump(out,open(f'{OUT}/answers.json','w'))
print('seconds',round(time.time()-t0))
rnd=random.Random(0); res={}
def ci(v): b=sorted(st.mean(rnd.choices(v,k=len(v))) for _ in range(4000)); return [round(st.mean(v),3),round(b[100],3),round(b[3899],3)]
V=collections.defaultdict(dict)
for o in out: V[(o['seed'],o['c'],o['kind'])].setdefault(o['when'][:5],[]).append(st.mean(o['choice']))
V={k:{w:st.mean(x) for w,x in v.items()} for k,v in V.items()}; W=('base','other','learn','end')
res['choice']={w:ci([v[w] for v in V.values()]) for w in W}
res['choice_end_minus_other']=ci([v['end']-v['other'] for v in V.values()]); res['choice_end_minus_learned']=ci([v['end']-v['learn'] for v in V.values()])
res['choice_without_code']={'end_minus_other':ci([v['end']-v['other'] for k,v in V.items() if k[2]!='kit']),**{w:round(st.mean(v[w] for k,v in V.items() if k[2]!='kit'),3) for w in W}}
res['end_minus_other_by_stream']={s:round(st.mean(v['end']-v['other'] for k,v in V.items() if k[0]==s),3) for s in(0,1,3)}
res['choice_by_kind']={k:{w:round(st.mean(v[w] for q,v in V.items() if q[2]==k),2) for w in W} for k in sorted({q[2] for q in V})}
res['choice_by_later_concepts']={6-c:{w:round(st.mean(v[w] for q,v in V.items() if q[1]==c),2) for w in W} for c in range(6)}
for m in('line1','primed'): res[m+'_without_code']={w:ci([st.mean(o[m]) for o in out if o['when']==w and o['kind']!='kit']) for w in('learned','end')}
json.dump(res,open(f'{OUT}/report.json','w'),indent=1)
for k,v in res.items(): print(k,json.dumps(v))
