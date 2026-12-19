"""Independent serialization and byte-level equality checks for the two CT2 conversions."""
from compare import *
def check(t1,t2):
    tags=[t1,t2]
    idx={t:load_index(t,p) for t,r,p in snapshots() if t in tags}
    keys=sorted(k for k in idx[t1] if k!='proj_out.weight')
    assert len(keys)==1259
    extras=set(idx[t2])-set(keys)
    assert len(extras)==96 and all(k.endswith('.k_proj.bias') for k in extras)
    groups=defaultdict(list)
    for k in keys:groups['.'.join(k.split('.')[:4])].append(k)
    h={t:hashlib.sha256() for t in tags}
    with cf.ThreadPoolExecutor(12) as pool:
        for group,ks in groups.items():
            val=fetch(pool,{(t,k):idx[t][k] for t in tags for k in ks})
            for k in ks:
                a,b=[val[t,k] for t in tags]
                assert np.array_equal(a,b)
                for tag,ar in zip(tags,[a,b]):
                    assert idx[tag][k].shape==idx[t1][k].shape
                    h[tag].update(k.encode()+b'\0'+str(idx[tag][k].shape).encode()+b'\0')
                    h[tag].update(ar.astype('<f2',copy=False).tobytes())
            del val
        if 'proj_out.weight' in idx[t1]:
            val=fetch(pool,{k:idx[t1][k] for k in ['proj_out.weight','model.decoder.embed_tokens.weight']})
            a,b=val.values()
            assert np.array_equal(a.view('<u2'),b.view('<u2'))
    for t in tags:yield dict(tag=t,tensors=len(keys),fp16_canonical_hash=h[t].hexdigest())
if __name__=='__main__':
    rows('canonical.tsv',itertools.chain(check('HF','CT'),check('V2','SY')))
