import json,hashlib
from collections import Counter
from pathlib import Path
from audit import gate
data=json.load(open('wine.json'))
plan=json.load(open('plan.json'))
assert plan['inputs']==hashlib.sha256(Path('wine.json').read_bytes()).hexdigest()
assert len(set(data['examples']+sum([r['ids'] for r in data['keys']],[])))==117
total=Counter()
for w,k in enumerate(data['keys']):
 y=k['truth']; refs={i:y[i] for i in k['refs']}
 calls=[]
 for t in range(3):
  a=json.load(open(f'call{w}{t}.json'))
  z=json.loads(a['choices'][0]['message']['content'])
  if len(z)!=27 or not set(z)<=set('ABC'):print('invalid',w,t,len(z));z=None
  calls.append(z)
  total['tokens']+=a['usage']['total_tokens']
 print(w,[z and sum(z[i]==v for i,v in refs.items()) for z in calls])
 for rule in ('first','schema','reference','concentration','vote','unanimous'):
  n=3
  if rule in ('vote','unanimous'):
   pred=[None]*27 if None in calls else [Counter(v).most_common(1)[0][0] if rule=='vote' or len(set(v))==1 else None for v in zip(*calls)]
  else:
   pred=[None]*27
   for n,z in enumerate(calls,1):
    if z is None:
     if rule=='first':break
     continue
    if rule in ('first','schema') or (rule=='reference' and gate(dict(enumerate(z)),refs)) or (rule=='concentration' and max(Counter(z).values())<25):
     pred=z;break
  total[rule+' calls']+=n
  for i,v in enumerate(pred):
   if i not in refs:total[rule+(' reject' if v is None else ' correct' if v==y[i] else ' wrong')]+=1
print(total)
