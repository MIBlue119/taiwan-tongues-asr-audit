from common import *
import numpy as np,json
from opencc import OpenCC
from safetensors import safe_open
import torch as t
from scipy.stats import rankdata
tc=OpenCC('s2t');sc=OpenCC('t2s')
v=load('tokens')
idmap={json.loads(r['decoded']):int(r['id']) for r in v if r['group'] in ('Han_T','Han_S')}
pairs=[(i,idmap[sc.convert(s)]) for s,i in idmap.items() if v[i]['group']=='Han_T' and len(s)==1 and sc.convert(s) in idmap and tc.convert(sc.convert(s))==s]
def emb(k):
    key='model.decoder.embed_tokens.weight'
    if k=='TW':return t.load(path(k)/'pytorch_model.bin',map_location='cpu',mmap=True,weights_only=True)[key]
    for f in sorted(path(k).glob('model*.safetensors')):
        with safe_open(f,framework='pt') as h:
            if key in h.keys():return h.get_tensor(key).float()
def stats(k,x,y,measure):
    z=x-y
    return dict(model=k,measure=measure,pairs=len(z),T_median=np.median(x),S_median=np.median(y),T_less=(z<0).sum(),delta_q25=np.percentile(z,25),delta_median=np.median(z),delta_q75=np.percentile(z,75))
summary=[];table=[]
ix,iy=np.array(pairs).T
for k in models+['SYN']:
    if k=='SYN':
        n=t.tensor(np.loadtxt(OUT/'rows_SYN.tsv',skiprows=1)[:,1])
        cos=np.loadtxt(OUT/'syn_cos.tsv',skiprows=1)
    else:
        d=emb(k)-emb('V2' if k!='SH' else 'B25')
        n=d.norm(dim=1)
        # exclude all Han from reference, to avoid estimating a direction on tested pairs
        mask=t.tensor([int(r['id'])<50257 and not r['group'].startswith('Han') for r in v])
        a=d[mask].mean(0)
        cos=((d@a)/(n*a.norm()).clamp_min(1e-20)).numpy()
    for name,vec in [('norm',n.numpy()),('cos_nonHan',cos)]:
        summary.append(stats(k,vec[ix],vec[iy],name))
    for i,j in pairs:
        table.append(dict(model=k,T=json.loads(v[i]['decoded']),S=json.loads(v[j]['decoded']),T_id=i,S_id=j,T_norm=float(n[i]),S_norm=float(n[j]),T_cos=cos[i],S_cos=cos[j],T_demo=sum(int(v[i][l]) for l in langs),S_demo=sum(int(v[j][l]) for l in langs)))
save('pair_summary',summary);save('pairs',table)
