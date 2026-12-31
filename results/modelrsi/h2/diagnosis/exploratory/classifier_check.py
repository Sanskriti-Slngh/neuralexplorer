"""Exploratory, after the verdict: can a trivial classifier name the planted fault from the reports Qwen saw? CPU, 45 s. Run from modelrsi/ with .venv/bin/python."""
import json,sys,random,statistics as st
sys.path[:0]=['.','scripts']
from h2_diagnosis import *
from mrsi.generator import signals
R=json.load(open(OUT+"/runs.json")); N=list(LEARNERS); F=list(FAULTS)
def feats(n,u,kind):
    r=R[f"{n}|{u}"]; f=[]
    if kind in("scores","report","report+tests","all"): f+=list(r["scores"].values())
    if kind in("report","report+tests","all"): f+=list(signals([r]).values())
    if kind in("report+tests","all"): f+=[R[f"{n}+{p}|{u}"]["scores"]["performance"]-r["scores"]["performance"] for p in PROBES]
    if kind in("loss curves","all"):
        L=r["losses"]; k=len(L[0]); f+=[st.mean(l[i] for l in L) for i in range(k)]
    return f
def run(kind,rel,labels=None,classes=F):
    X={(n,u):feats(n,u,kind) for n in N for u in UNITS}
    if rel: X={(n,u):[a-b for a,b in zip(v,X["healthy",u])] for (n,u),v in X.items()} if True else X
    lab=labels or {(n,u):n for n in classes for u in UNITS}; hit={}
    for u in UNITS:
        tr=[k for k in lab if k[1]!=u]; d=len(X[tr[0]])
        sd=[st.pstdev(X[k][i] for k in tr) for i in range(d)]
        c={y:[st.mean(X[k][i] for k in tr if lab[k]==y) for i in range(d)] for y in {lab[k] for k in tr}}
        for k in lab:
            if k[1]==u:
                g=min(c,key=lambda y:st.mean(((X[k][i]-c[y][i])/sd[i])**2 for i in range(d) if sd[i]>1e-9)); hit[k]=(g,g==lab[k])
    return hit
rnd=random.Random(0)
for kind in("scores","report","report+tests","loss curves","all"):
    for rel in(False,True):
        h=run(kind,rel); acc=st.mean(v[1] for v in h.values())
        null=[]
        for _ in range(200):
            lab={}
            for u in UNITS:
                p=F[:]; rnd.shuffle(p); lab.update({(n,u):y for n,y in zip(F,p)})
            null.append(st.mean(v[1] for v in run(kind,rel,lab).values()))
        cat=st.mean(CAT[v[0]]==CAT[k[0]] for k,v in h.items())
        print(f"{kind:13s} {'minus healthy' if rel else 'raw':13s} cause {acc:.2f} category {cat:.2f} | shuffled {st.mean(null):.2f}, max {max(null):.2f}")
h=run("report+tests",False)
for n in F: print(n,[h[n,u][0] if not h[n,u][1] else "ok" for u in UNITS])
print("loss curves identical to healthy:",[n for n in F if all(R[f'{n}|{u}']['losses']==R[f'healthy|{u}']['losses'] for u in UNITS)])
