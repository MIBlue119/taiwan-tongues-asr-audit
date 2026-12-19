"""Give each block a different set of unrestricted coefficients. Also split off the token table."""
from inventory import *
import numpy as np
from collections import defaultdict
def run():
    raw=defaultdict(list)
    with (out/'taiwan_tensors.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            k=r['tensor']
            if '.layers.' in k:g='.'.join(k.split('.')[:4])
            elif k=='model.decoder.embed_tokens.weight':g='tokens'
            else:g='other'
            raw[g].append(r)
    assert len(raw)==66
    def fits():
        for group,rs in raw.items():
            gram=defaultdict(float)
            for r in rs:
                a,b=r['left'],r['right']
                if a=='V2':gram[b,b]+=float(r['right_delta_sq'])
                else:
                    gram[a,b]+=float(r['delta_dot'])
                    gram[b,a]=gram[a,b]
            for cols in [('TH','TW','B25','SH'),('TH','TW','B25','SH','B26')]:
                X=np.array([[gram[a,b] for a in cols] for b in cols]);y=np.array([gram['HF',t] for t in cols])
                w=np.linalg.lstsq(X,y,rcond=None)[0]
                ss=gram['HF','HF']
                residual=ss-2*w@y+w@X@w
                yield dict(group=group,columns=','.join(cols),target_sq=ss,resid_sq=residual,explained=1-residual/ss,coefficients=','.join('%.10g'%a for a in w))
    fitted=list(fits())
    rows('layer_fit.tsv',fitted)
    def aggregate():
        for cols in sorted(set(x['columns'] for x in fitted)):
            for scope in ('blocks','all'):
                match=[r for r in fitted if r['columns']==cols and (scope=='all' or '.layers.' in r['group'])]
                yield dict(scope=scope,columns=cols,groups=len(match),explained=1-sum(r['resid_sq'] for r in match)/sum(r['target_sq'] for r in match),max_explained=max(r['explained'] for r in match))
    rows('layer_fit_summary.tsv',aggregate())
if __name__=='__main__':run()
