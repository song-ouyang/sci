import random,json,hashlib,requests,sys
from pathlib import Path
def save(name,obj):
 with open(name,'x') as f:json.dump(obj,f,indent=2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 if sys.argv[1]=='prepare':
  from sklearn.datasets import load_wine
  data=load_wine()
  rng=random.Random(412)
  pools=[[int(i) for i,x in enumerate(data.target) if x==k] for k in range(3)]
  for p in pools:rng.shuffle(p)
  examples=[p.pop() for p in pools for _ in range(3)]
  labels='ABC'
  def row(i):return ','.join(map(str,data.data[i]))
  prefix='Classify wine cultivars A/B/C from chemical measurements. Output ONLY a JSON array of 27 single letters in input order. Columns: '+','.join(data.feature_names)+'\nTraining rows with label first:\n'+'\n'.join(labels[data.target[i]]+','+row(i) for i in examples)+'\nUnlabelled rows:\n'
  prompts=[];keys=[]
  for w in range(4):
   ids=[p.pop() for p in pools for _ in range(9)]
   rng.shuffle(ids)
   refs=sorted(i for k in range(3) for i in rng.sample([j for j,x in enumerate(ids) if data.target[x]==k],3))
   prompts.append(prefix+'\n'.join(map(row,ids)))
   keys.append(dict(ids=ids,refs=refs,truth=[labels[data.target[i]] for i in ids]))
  save('wine.json',dict(examples=examples,keys=keys,prompts=prompts))
  save('plan.json',dict(inputs=sha('wine.json'),script=sha(__file__),model='deepseek-flash',temperature=.3,windows=4,attempts=3,rule='first valid >=8/9; concentration max<25; compare first, vote (first tie), unanimous only; invalid withheld; no replacement'))
 else:
  plan=json.load(open('plan.json'))
  assert plan['inputs']==sha('wine.json') and plan['script']==sha(__file__)
  key=next(l.split('=',1)[1].strip().strip('"') for l in open('../../.env') if l.startswith('DEEPSEEK_API_KEY='))
  for w,p in enumerate(json.load(open('wine.json'))['prompts']):
   for t in range(3):
    name=f'call{w}{t}.json'
    if Path(name).exists():continue
    r=requests.post('https://api.deepseek.com/chat/completions',headers={'Authorization':'Bearer '+key},json=dict(model=plan['model'],messages=[dict(role='user',content=p)],temperature=.3,max_tokens=250,thinking={'type':'disabled'}),timeout=35)
    print(name,r.status_code,flush=True)
    if not r.ok:print(r.json()['error']['message'][:120]);break
    a=r.json();save(name,{k:a[k] for k in ['model','created','choices','usage']})
   if not r.ok:break
