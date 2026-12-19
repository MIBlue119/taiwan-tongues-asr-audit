"""Measure radial coefficient outside a dominant update subspace (proxy only)."""
from common import *
from safetensors import safe_open
import torch as t
t.set_grad_enabled(False)
def subset(k):
    if k=='TW':
        z=t.load(path(k)/'pytorch_model.bin',weights_only=True,map_location='cpu',mmap=True)
        return {n:x for n,x in z.items() if keep(n)}
    return {n:s.get_tensor(n) for f in sorted(path(k).glob('model*.safetensors')) for s in [safe_open(f,framework='pt')] for n in s.keys() if keep(n)}
def keep(n):return n.endswith('.self_attn.q_proj.weight') or n=='model.decoder.embed_positions.weight'
def dot(x,y):return (x*y).sum(dtype=t.float64).item()
res=[];last=[]
for k in models:
    a=subset('B25' if k=='SH' else 'V2')
    b=subset(k)
    t.manual_seed(852)
    for n in sorted(a):
        x=a[n].float();y=b[n].float()
        if 'positions' in n:
            xc=x.to(b[n].dtype).float()
            dist=(y-xc).norm(dim=1)
            for j in range(len(x)):
                u=x[j].double(); v=y[j].double()
                alpha=dot(u,v)/dot(u,u)
                last.append(dict(model=k,index=j,cast_delta=dist[j].item(),radial=alpha-1,residual=(v-alpha*u).norm().item()))
            continue
        d=y-x
        # Krylov range with 24 probes and 3 power iterations. Remove 16 leading left directions.
        q=t.randn(x.shape[1],24)
        for i in range(4):
            u=t.linalg.qr(d@q,mode='reduced').Q
            if i<3:q=t.linalg.qr(d.T@u,mode='reduced').Q
        r=u.T@d
        z=u@t.linalg.eigh(r@r.T).eigenvectors[:,-16:]
        xr=x-z@(z.T@x);dr=d-z@(z.T@d)
        res.append(dict(model=k,name=n,side=n.split('.')[1],radial=dot(x,d)/dot(x,x),residual_radial=dot(xr,dr)/dot(xr,xr),remaining=dot(dr,dr)/dot(d,d) if dot(d,d)>0 else 0))
save('q_projection',res)
save('positions_control',last)
