"""Post hoc finite schedule comparison. Python 3.9+, standard library only."""
import csv,itertools,json,statistics
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent

def panel(folder):
    arms=defaultdict(lambda:defaultdict(list))
    with (root/'inputs'/folder/'calls.csv').open() as f:
        for row in csv.DictReader(f):
            assert row['valid']=='True' and int(row['n_focal'])==18 and int(row['n_canary'])==9
            arms[row['arm']][row['block']].append(row)
    permutations=[]
    obs=cost=covered=disagree=changed=0
    detail=[]
    for arm,blocks in sorted(arms.items()):
        windows=[];actions=[]
        for block,rows in sorted(blocks.items()):
            w=sorted(rows,key=lambda x:int(x['slot']))
            assert len(w)==len(set(r['slot'] for r in w))==3
            windows.append([int(r['focal_correct']) for r in w])
            ref=[int(r['canary_correct'])>=8 for r in w]
            conc=[int(r['modal_all'])<25 for r in w]
            disagree+=sum(a!=b for a,b in zip(ref,conc))
            r=ref.index(True)+1 if any(ref) else 0
            c=conc.index(True)+1 if any(conc) else 0
            changed+=int(c!=r)
            actions.append(r) # 0 = spend all 3 and withhold
            obs+=windows[-1][r-1] if r else 0
            cost+=r or 3
            covered+=18 if r else 0
            detail.append([arm,block,ref,conc,r,c,windows[-1]])
        assert len(windows)==3
        schedules=sorted(set(itertools.permutations(actions)))
        permutations.append([sum(out[k-1] if k else 0 for out,k in zip(windows,assignment)) for assignment in schedules])
    totals=sorted(map(sum,itertools.product(*permutations)))
    assert obs in totals
    return dict(calls=cost,released=covered,reference_correct=obs,disagreeing_calls=disagree,changed_windows=changed,
                schedules=len(totals),mean=statistics.mean(totals),minimum=min(totals),maximum=max(totals),
                equal=totals.count(obs),better=sum(t>obs for t in totals),yields=totals,windows=detail)

if __name__=='__main__':
    results={x:panel(path) for x,path in [('initial','canary_controls_v2'),('followup','canary_stability_v2/analysis')]}
    for name,p in results.items():
        print(name,{k:v for k,v in p.items() if k!='windows'})
    (root/'matched.json').write_text(json.dumps(results,indent=2)+'\n')
