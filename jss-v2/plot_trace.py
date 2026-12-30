"""Draw Figure 1 from the archived schedule data and the frozen Wine responses."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from collections import Counter
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
def load(root):
    panels=json.loads((root/'matched.json').read_text())
    traces=[]
    for panel,arm,b in [('initial','C','3'),('initial','R','3'),('followup','C','2'),('followup','R','3')]:
        (a,k,g,c,r,s,y),=[w for w in panels[panel]['windows'] if w[:2]==[arm,b]]
        traces.append((('Initial' if panel=='initial' else 'Follow-up')+'   '+a+k,g,c,y))
    item=json.loads((root/'wine.json').read_text())['keys'][3]
    g=[];c=[];y=[]
    for i in range(3):
        p=json.loads(json.loads((root/f'call3{i}.json').read_text())['choices'][0]['message']['content'])
        ok=len(p)==27 and set(p)<=set('ABC')
        g.append(ok and sum(p[j]==item['truth'][j] for j in item['refs'])>=8)
        c.append(ok and max(Counter(p).values())<25)
        y.append(sum(p[j]==item['truth'][j] for j in range(27) if j not in item['refs']) if ok else None)
    traces.append(('Wine   4',g,c,y))
    return traces
def render(root,output):
    fig,ax=plt.subplots(figsize=(7.6,3.62))
    ax.set(xlim=(0,10),ylim=(0,6.5))
    ax.axis('off')
    navy='#162c40';green='#006554';gray='#5b6671';brown='#a03812'
    def put(x,y,text,col=navy,bold=False,size=9,align='center'):
        ax.text(x,y,text,ha=align,va='center',color=col,weight='bold' if bold else 'normal',size=size)
    put(.05,6.12,'Window',bold=True,align='left')
    for i,x in enumerate((3,4.85,6.7)):put(x,6.12,'Attempt '+str(i+1),bold=True)
    put(8.86,6.12,'Correct targets',bold=True)
    ax.plot([0,10],[5.83,5.83],color=navy,lw=1)
    for j,(name,g,c,y) in enumerate(load(root)):
        h=5.35-j*.95
        put(.05,h,name,bold=True,align='left')
        for i,x in enumerate((3,4.85,6.7)):
            reached=[v[i] and not any(v[:i]) for v in (c,g)]
            label=('Both' if all(reached) else 'Count only' if reached[0] else 'Key only' if reached[1] else 'Unused' if all(any(v[:i]) for v in (c,g)) else 'Invalid' if y[i] is None else 'Retry')
            if label=='Unused' and c[i]!=g[i]:label='Unused*'
            fill,ink=('#d9f0eb',green) if 'Key only'==label else ('#ffebdc',brown) if label=='Count only' else ('#e3ebf4',navy) if label=='Both' else ('#f3f5f7',gray)
            ax.add_patch(FancyBboxPatch((x-.84,h-.33),1.68,.66,boxstyle='round,pad=0,rounding_size=0.05',fc=fill,ec='none'))
            put(x,h,label,ink,any(reached),9)
        start,end=y[c.index(True)],y[g.index(True)]
        put(8.86,h,f'{start}   →   {end}',green if end!=start else navy,end!=start,10)
    ax.plot([0,10],[1.03,1.03],color='#a6b4c0',lw=.8)
    put(.05,.63,'Count = concentration rule     Key = reference rule     Both = same attempt selected',align='left',size=8.6)
    put(.05,.20,'Counts show correct labels out of 18, count rule to key rule. *Verdicts differed after release.',align='left',size=8.3)
    fig.subplots_adjust(0,0,1,1)
    fig.savefig(output,metadata={'CreationDate':None,'ModDate':None})
if __name__=='__main__':
    render(Path(__file__).resolve().parent,'Figure1.pdf')
