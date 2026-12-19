"""Aggregate squared norms and dot products across tensors, and bound linear merges."""
from inventory import *
import math, statistics, sys, itertools
from collections import defaultdict

def summarize(scope,pair,rs):
    def total(k):return math.fsum(float(r[k]) for r in rs)
    a,b,d,s,B=[total(k) for k in ('left_delta_sq','right_delta_sq','delta_dot','diff_sq','base_sq')]
    eq=sum(int(r['eq']) for r in rs); n=sum(int(r['n']) for r in rs)
    cs=[float(r['delta_cos']) for r in rs if r['delta_cos']]
    sortedrels=sorted(float(r['rel_base']) for r in rs if r['rel_base'])
    return dict(scope=scope,left=pair[0],right=pair[1],tensors=len(rs),identical=sum(r['n']==r['eq'] for r in rs),
        n=n,eq=eq,eq_frac=eq/n,eq16=int(total('eq_after_fp16')) if rs[0]['eq_after_fp16'] else '',
        rel_base=math.sqrt(s/B) if B else '',cos=d/math.sqrt(a*b) if a*b else '',
        median_rel=statistics.median(sortedrels) if sortedrels else '',median_cos=statistics.median(cs) if cs else '',
        left_delta_sq=a,right_delta_sq=b,delta_dot=d,diff_sq=s,base_sq=B)
def run(mode):
    pairs=defaultdict(list)
    for r in csv.DictReader((out/(mode+'_tensors.tsv')).open(),delimiter='\t'):
        assert r['diff_sq'] is not None
        pairs[r['left'],r['right']].append(r)
    assert len({len(x) for x in pairs.values()})==1
    sequences={tuple(r['tensor'] for r in rs) for rs in pairs.values()}
    assert len(sequences)==1
    ks=next(iter(sequences))
    if mode not in ['test','part']:assert len(ks)==1259 and len(set(ks))==1259
    byscope=defaultdict(list)
    for i,k in enumerate(ks):
        side=k.split('.')[1]
        groups=['all',side]
        if '.layers.' in k:
            groups.extend(['blocks','.'.join(k.split('.')[1:4])])
            if k.endswith('.weight') and 'norm' not in k:groups.append('matrix')
        else:groups.append('nonblock')
        for g in groups:byscope[g].append(i)
    data=[summarize(g,pair,[rs[i] for i in indices]) for g,indices in byscope.items() for pair,rs in pairs.items()]
    rows(mode+'_summary.tsv',[r for r in data if 'layers' not in r['scope']])
    rows(mode+'_layers.tsv',[r for r in data if 'layers' in r['scope']])
    import numpy as np
    def fit():
        for group in ('all','blocks','matrix','encoder','decoder'):
            gram={}
            for r in data:
                if r['scope']!=group:continue
                a,b=r['left'],r['right']
                gram[a,b]=gram[b,a]=r['delta_dot']
                gram[a,a]=r['left_delta_sq'];gram[b,b]=r['right_delta_sq']
            pool=[t for t in ('TH','B25','SH','B26','TW','DR','WT','WV') if (t,t) in gram]
            for size in range(1,len(pool)+1):
                for subset in itertools.combinations(pool,size):
                    X=np.array([[gram[a,b] for a in subset] for b in subset])
                    y=np.array([gram[a,'HF'] for a in subset])
                    w=np.linalg.lstsq(X,y,rcond=None)[0]
                    residual=gram['HF','HF']-2*(w@y)+w@X@w
                    yield dict(scope=group,columns=','.join(subset),coefficients=','.join('%.12g'%c for c in w),
                        explained=1-residual/gram['HF','HF'],residual_ratio=math.sqrt(max(0.,residual)/gram['HF','HF']))
    rows(mode+'_merges.tsv',fit())
    for r in data:
        if r['scope']=='all':print(mode,r['left'],r['right'],r['n'],r['identical'],r['eq'],r['rel_base'],r['cos'])
if __name__=='__main__':
    for mode in sys.argv[1:]:run(mode)
