from common import *
import torch as t, numpy as np, sys, time
from safetensors import safe_open
t.set_grad_enabled(False)
emb='model.decoder.embed_tokens.weight'
def weights(k):
    if k=='TW':
        return t.load(path(k)/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
    return {name:s.get_tensor(name) for f in sorted(path(k).glob('model*.safetensors'))
            for s in [safe_open(f,framework='pt',device='cpu')] for name in s.keys()}
def spectrum(d):
    x=d.flatten(1)
    if x.shape[0]>x.shape[1]: x=x.T
    # Eigenvalues of smaller Gram matrix, for energy statistics, not numerical rank.
    g=x@x.T
    z=t.linalg.eigvalsh(g).double().flip(0).clamp_min(0).numpy()
    if not z[0]:return [0]*11
    p=z/z.sum()
    c=np.cumsum(p)
    return [z[0]**.5,1/p[0],np.exp(-np.dot(p,np.log(p.clip(min=1e-100)))),
            np.searchsorted(c,.9)+1,*[c[i-1] for i in (1,8,32,128)],
            *[z[i-1]**.5 for i in (8,32,128)]]
def group(n):
    s=n.split('.')[1]
    if n==emb:return 'token'
    if 'embed_positions' in n:return s+'_pos'
    return s
def measure(k):
    start=time.time()
    base='B25' if k=='SH' else 'V2'
    a,b=weights(base),weights(k)
    out='proj_out.weight'
    if out in b: assert t.equal(b[out],b[emb])
    assert set(a)==set(b)-{out}
    rows=[]; sp=[]; sample=[]; rng=np.random.default_rng(771)
    for j,n in enumerate(sorted(a)):
        if j%200==0:print(k,j,round(time.time()-start,1),flush=True)
        x=a[n].float(); y=b[n].float()
        assert x.shape==y.shape
        d=y-x
        if n==emb:
            norms=d.norm(dim=1,dtype=t.float64).numpy()
            np.savetxt(OUT/f'rows_{k}.tsv',np.column_stack([np.arange(len(x)),norms,x.norm(dim=1).numpy(),(x*d).sum(1).numpy(),(d!=0).sum(1).numpy()]),delimiter='\t',header='id\tdelta\tbase_norm\tdot\tchanged',comments='',fmt=['%d','%.10g','%.9g','%.9g','%d'])
        # exact maxima. outward is distance to segment [0,w0] under any shrinkage.
        ad=d.abs()
        i=ad.argmax().item()
        away=(y-x.clamp_min(0)).clamp_min_(0)+(x.clamp_max(0)-y).clamp_min_(0)
        m=away.argmax().item()
        ix=rng.integers(0,d.numel(),size=round(d.numel()/256))
        sample.append(ad.view(-1).numpy()[ix])
        def val(z,q):return z.view(-1)[q].item()
        def dot(u,v):return (u*v).sum(dtype=t.float64).item()
        layer='.'.join(n.split('.')[1:4]) if '.layers.' in n else ''
        cat='LN_'+n.split('.')[-1] if 'layer_norm' in n else 'bias' if n.endswith('bias') else 'weight'
        row=dict(model=k,base=base,name=n,layer=layer,group=group(n),category=cat,dtype=str(b[n].dtype),
          count=x.numel(),equal=(x==y).sum().item(),base2=dot(x,x),delta2=dot(d,d),dot=dot(x,d),
          max_abs=val(ad,i),idx=i,x=val(x,i),y=val(y,i),outward=val(away,m),idx_out=m,x_out=val(x,m),y_out=val(y,m))
        rows.append(row)
        del ad,away
        if d.ndim>=2:
            vals=spectrum(d)
            sp.append(dict(model=k,name=n,group=group(n),layer=layer,**dict(zip('s1 stable entropy_energy r90 e1 e8 e32 e128 s8 s32 s128'.split(),vals))))
    v=np.concatenate(sample)
    save('tensors_'+k,rows);save('spectrum_'+k,sp)
    save('tail_'+k,[dict(model=k,n=len(v),**{'p'+str(p):q for p,q in zip([50,90,99,99.9,99.99,99.999],np.percentile(v,[50,90,99,99.9,99.99,99.999]))},max_abs=max(r['max_abs'] for r in rows),outward=max(r['outward'] for r in rows),tied=out in b)])
    print(k,'done',time.time()-start,flush=True)
for k in sys.argv[1:] or models:measure(k)
