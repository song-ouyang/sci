import csv, itertools, random, statistics
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
def gate(pred,refs):
    if len(refs)!=9 or len(pred)!=27 or not refs.keys()<=pred.keys(): raise ValueError('Invalid batch')
    return sum(pred[k]==v for k,v in refs.items())>=8
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def replay(base):
    calls=rows(base/'calls.csv')
    assert all(c['valid']=='True' for c in calls)
    windows={}
    for c in calls:windows.setdefault((c['arm'],c['block']),[]).append(c)
    trans=Counter()
    cases={}
    for c in rows(base/'policy_cases.csv'):
        cases[c['arm'],c['block'],c['id'],c['policy']]=c['action'].split('_')[-1]
    for (a,b,i,p),v in cases.items():
        if p=='Single':trans[v,cases[a,b,i,'Known_answer']]+=1
    print(trans)
    # Assign the observed attempt counts uniformly across windows.
    # For each budget, choose the last attempt without seeing its output.
    costs=[]; scores=[]; real=0
    for w in windows.values():
        w.sort(key=lambda c:int(c['slot']))
        assert len(w)==len({c['slot'] for c in w})==3
        k=next((i for i,c in enumerate(w) if int(c['canary_correct'])>=8),None)
        costs.append(3 if k is None else k+1)
        scores.append([int(c['focal_correct']) for c in w])
        if k is not None:real+=scores[-1][k]
    vals=[sum(s[k-1] for k,s in zip(perm,scores)) for perm in sorted(set(itertools.permutations(costs)))]
    print(costs,real,len(vals),min(vals),statistics.mean(vals),max(vals))
def digits():
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    x,y=load_digits(return_X_y=True)
    a,b,c,d=train_test_split(x,y,stratify=y,test_size=.4,random_state=42)
    out=LogisticRegression(max_iter=3000).fit(a/16,c).predict(b/16)
    rng=random.Random(42)
    stats=Counter()
    for _ in range(1000):
        idx=rng.sample(range(len(d)),27)
        refs={k:d[i] for k,i in enumerate(idx[:9])}
        for name in ('clean','global','local','constant'):
            pred=dict(enumerate(out[idx]))
            for k in range(27):
                if name=='global' or (name=='local' and k>=24):pred[k]=(pred[k]+1)%10
                if name=='constant':pred[k]=0
            passed=gate(pred,refs)
            stats[name]+=int(passed)
            stats[name+' concentration']+=int(max(Counter(pred.values()).values())<25)
            stats[name+' errors']+=sum(pred[k]!=d[idx[k]] for k in range(9,27)) if passed else 0
    print(sklearn.__version__,len(d),stats)
if __name__=='__main__':
    for name in ('canary_controls_v2','canary_stability_v2/analysis'):replay(D/'inputs'/name)
    digits()
