"""One common basis for every large-shaped snapshot. No repository imports."""
from compare import *
from dataclasses import replace
tags='V2 HF CT SY V1 TH TW B25 SH B26 NY OU XA'.split()
token='model.decoder.embed_tokens.weight'
def run():
    pins=list(snapshots())
    found=sorted((p.parent.parent.name,p.name) for p in hub.glob('models--*/snapshots/*') if p.is_dir())
    assert found==sorted((p.parent.parent.name,p.name) for t,r,p in pins), 'cache changed, review pins'
    idx={t:load_index(t,p) for t,r,p in pins}
    keys=sorted(idx['V2'])
    assert len(keys)==1259
    def manifest():
        for t,r,p in pins:
            m=idx[t]
            shape=m['model.encoder.conv1.weight'].shape
            num=[len({k.split('.')[3] for k in m if k.startswith('model.'+side+'.layers.')}) for side in ['encoder','decoder']]
            dims=(*shape[:2],*num)
            assert (dims==(1280,80,32,32))==(t in tags)
            extra=set(m)-set(keys)
            if t in tags:
                assert not set(keys)-set(m) and all(k.endswith('.k_proj.bias') or k=='proj_out.weight' for k in extra)
                assert all(m[k].shape==idx['V2'][k].shape for k in keys if k!=token)
            yield dict(tag=t,folder=p.parent.parent.name,repo=r,revision=p.name,d_model=shape[0],n_mels=shape[1],encoder=num[0],decoder=num[1],vocab=m[token].shape[0],dtype=','.join(sorted({v.dtype for v in m.values()})),indexed=len(m),extra_k_bias=sum(k.endswith('.k_proj.bias') for k in extra),extra_projection=int('proj_out.weight' in extra),ct_alias=int((p/'model.bin').exists()),compared='full' if t in tags else 'excluded by shape')
    rows('cache.tsv',manifest())
    print('Indexed',flush=True)
    with cf.ThreadPoolExecutor(int(os.getenv('READERS','12'))) as pool:
        checks=[]
        for t in tags:
            extra={k:idx[t][k] for k in set(idx[t])-set(keys)}
            if 'proj_out.weight' in extra:extra[token]=idx[t][token]
            ex=fetch(pool,extra)
            for k,x in sorted(ex.items()):
                if k==token:continue
                ok=np.array_equal(x.view('u1'),ex[token].view('u1')) if k=='proj_out.weight' else not np.count_nonzero(x)
                assert ok
                checks.append(dict(tag=t,name=k,n=len(x),verified='same bytes as token table' if k=='proj_out.weight' else 'zero'))
            del ex
        rows('extra_checks.tsv',checks)
        groups=defaultdict(list)
        for k in keys:
            groups['.'.join(k.split('.')[:4]) if '.layers.' in k else k].append(k)
        def outputs():
            m=len(tags)
            for g,ks in groups.items():
                count=min(idx[t][token].shape[0] for t in tags) if g==token else 1
                # All pinned tables have the same number of physical rows. A future
                # addition must be ID-checked separately before interpreting a prefix.
                assert g!=token or count==51865
                for row in range(0,count,2048):
                    parts={(t,k):idx[t][k] for k in ks for t in tags}
                    if g==token:
                        for slot,v in parts.items():
                            stride=(v.end-v.start)//v.shape[0]
                            parts[slot]=replace(v,start=v.start+row*stride,shape=(min(2048,count-row),v.shape[1]))
                    vals=fetch(pool,parts)
                    for k in ks:
                        if not row:
                            n=0; G=np.zeros((m,m)); E=np.zeros((m,m),dtype='int64')
                            bits=np.zeros_like(E); rounded=np.zeros(m,dtype='int64')
                            err16=np.zeros(m)
                        length=len(vals['V2',k]); n+=length
                        for pos in range(0,length,131072):
                            x=np.empty((m,min(length-pos,131072)),dtype='float32')
                            for i,t in enumerate(tags):
                                v=vals[t,k][pos:pos+131072]
                                x[i]=(v.astype('uint32')<<16).view('float32') if v.dtype==np.uint16 else v
                            assert np.isfinite(x).all()
                            b=x.view('uint32')
                            for j in range(m):
                                # For FP16-target equality, compare even BF16 after actual FP16 rounding.
                                half=x[j].astype('float16').astype('float32')
                                rounded[j]+=np.count_nonzero(half==x[1])
                                e=half.astype('float64')-x[1]
                                err16[j]+=e@e
                                for i in range(j):
                                    eq=np.count_nonzero(x[i]==x[j])
                                    E[i,j]+=eq
                                    if eq==x.shape[1] and np.array_equal(b[i],b[j]):bits[i,j]+=eq
                            d=x.astype('float64')
                            d[1:]-=d[0]
                            G+=d@d.T
                        if row+2048<count:continue
                        for r in describe(tags,n,G,E,np.zeros_like(E)):
                            i,j=tags.index(r['left']),tags.index(r['right'])
                            q=j if i==1 else (i if j==1 else None)
                            r['eq_after_fp16']=int(rounded[q]) if q is not None else ''
                            r['diff_sq_fp16']=err16[q] if q is not None else ''
                            r['left_sq']=G[0,0]+(G[i,i]+2*G[0,i] if i else 0.)
                            r['right_sq']=G[0,0]+G[j,j]+2*G[0,j]
                            r['same_bits_f32']=int(bits[i,j]==n)
                            r['same_bits_native']=int(bits[i,j]==n and idx[tags[i]][k].dtype==idx[tags[j]][k].dtype)
                            yield dict(tensor=k,**r)
                    del vals
                print(g,flush=True)
        rows('joint_tensors.tsv',outputs())
if __name__=='__main__':run()
