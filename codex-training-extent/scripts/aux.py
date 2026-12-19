from common import *
import torch as t, numpy as np, json
from safetensors import safe_open
def read(k,n):
    if k=='TW':return t.load(path(k)/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)[n].float()
    for f in sorted(path(k).glob('model*.safetensors')):
        with safe_open(f,framework='pt') as s:
            if n in s.keys():return s.get_tensor(n).float()
def norm(x):return x.norm(dim=1,dtype=t.float64)
emb='model.decoder.embed_tokens.weight'
pos='model.decoder.embed_positions.weight'
cast=[]
a=read('V2',emb)
b=read('HF',emb)
d=b-a
# Common direction estimated using ordinary rows. No demo text used.
v=d[:50257].mean(0);v=v/v.norm()
proj=d@v
orth=norm(d-proj[:,None]*v)
rows=norm(d)
save('token_projection',(dict(id=i,cos=float(proj[i]/rows[i]),orth=float(orth[i]),fp16=float(h),bf16=float(bf)) for i,(h,bf) in enumerate(zip(norm(a-a.half().float()).tolist(),norm(a-a.bfloat16().float()).tolist()))))
p=[]; tok=[]
for k in models:
    base='B25' if k=='SH' else 'V2'
    def vocab(tag):return json.load(open(path(tag)/'vocab.json'))
    assert {s:i for s,i in vocab(k).items() if i<50257}=={s:i for s,i in vocab('V2').items() if i<50257}
    x=read(base,pos);y=read(k,pos)
    r=norm(y-x).numpy(); cast16=norm(x-x.half().float()).numpy()
    for i,val in enumerate(r):p.append(dict(model=k,index=i,norm=val,fp16_cast=cast16[i]))
    tok.append(dict(model=k,ordinary_vocab_agrees=True,size=len(vocab(k)),moved_positions=(r>0).sum(),last_pos=np.flatnonzero(r)[-1] if r.max() else '',median=np.median(r),tail_32_median=np.median(r[-32:]),peak=r.max()))
save('positions',p);save('positions_summary',tok)
with safe_open(path('V2')/'model.safetensors',framework='pt') as s, safe_open(path('B25')/'model.safetensors',framework='pt') as z:
    for n in s.keys():
        x=s.get_tensor(n).float()
        def ss(y): return y.square().sum(dtype=t.float64).item()
        y=z.get_tensor(n).float()
        xc=x.bfloat16().float()
        cast.append(dict(name=n,n=x.numel(),base2=ss(x),fp16_delta2=ss(x.half().float()-x),bf16_delta2=ss(xc-x),B25_vs_bf16_delta2=ss(y-xc),B25_eq_bf16=int((y==xc).sum())))
save('cast',cast)
save('cast_summary',[dict(var=key,rel=(sum(row[key] for row in cast)/sum(row['base2'] for row in cast))**.5,B25_eq_bf16=sum(r['B25_eq_bf16'] for r in cast)/sum(r['n'] for r in cast)) for key in ['fp16_delta2','bf16_delta2','B25_vs_bf16_delta2']])
