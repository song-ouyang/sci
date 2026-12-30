import csv,json,unittest
from pathlib import Path
from collections import Counter
from matched import panel
from itertools import product
HERE=Path(__file__).resolve().parent
class Checks(unittest.TestCase):
    def test_matched(self):
        for name,arms,resources,out in [('canary_controls_v2','CHR',(17,126),(108,65,123,1,2,0)),('canary_stability_v2/analysis','CR',(9,108),(9,66,100,1,10,2))]:
            m=panel(name)
            self.assertEqual((m['calls'],m['released']),resources)
            self.assertEqual(tuple(m[k] for k in ('schedules','minimum','maximum','equal','disagreeing_calls','changed_windows')),out)
            self.assertEqual(m['maximum'],m['reference_correct'])
            # Brute force independent verification using every possible action per window.
            hist=Counter()
            for choices in product(range(4),repeat=len(m['windows'])):
                if all(Counter(choices[j:j+3])==Counter(w[4] for w in m['windows'][j:j+3]) for j in range(0,len(choices),3)):
                    hist[sum(w[6][x-1] for x,w in zip(choices,m['windows']) if x)]+=1
            self.assertEqual(hist,Counter(m['yields']))
            with (HERE/'inputs'/name/'policy_cases.csv').open() as stream:
                cases=list(csv.DictReader(stream))
            for a,b,g,c,k,l,s in m['windows']:
                for policy,h in [('Known_answer',k),('Collapse_90',l)]:
                    selected=[r for r in cases if (r['arm'],r['block'],r['policy'])==(a,b,policy)]
                    self.assertEqual(len(selected),18)
                    self.assertEqual(sum(r['action']=='accepted_correct' for r in selected),s[h-1] if h else 0)
                    self.assertEqual(sum(r['action'].startswith('accepted_') for r in selected),18 if h else 0)
    def test_wine(self):
        data=json.loads((HERE/'wine.json').read_text())
        valid=disagree=correct=err=0
        for j,window in enumerate(data['keys']):
            take=True
            for i in range(3):
                arr=json.loads(json.loads((HERE/f'call{j}{i}.json').read_text())['choices'][0]['message']['content'])
                self.assertEqual(len(arr),26 if j==3 and i in [0,2] else 27)
                if len(arr)!=27:continue
                valid+=1
                self.assertTrue(set(arr)<=set('ABC'))
                self.assertEqual(sum(arr[k]==window['truth'][k] for k in window['refs']),9)
                disagree+=max(Counter(arr).values())>=25
                if take:
                    n=sum(arr[k]==window['truth'][k] for k in range(27) if k not in window['refs'])
                    correct+=n;err+=18-n;take=False
        self.assertEqual((valid,disagree,correct,err),(10,0,67,5))
