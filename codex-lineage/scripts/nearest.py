"""Recompute the close XA/V2 ranking from CT/SY/XA, using direct differences, no Gram subtraction."""
from compare import *
from audit_tables import read
def run():
    tags=['CT','SY','XA']
    index={t:load_index(t,p) for t,r,p in snapshots() if t in tags}
    groups=defaultdict(list)
    for key in sorted(index['CT']):
        if key.endswith('.k_proj.bias'):continue
        group='.'.join(key.split('.')[1:4]) if '.layers.' in key else key
        groups[group].append(key)
    assert sum(map(len,groups.values()))==1259
    data=[]
    with cf.ThreadPoolExecutor(12) as pool:
        for group,ks in groups.items():
            vals=fetch(pool,{(t,k):index[t][k] for t in tags for k in ks})
            sums=np.zeros(7); n=0
            for k in ks:
                n+=len(vals['CT',k])
                for offset in range(0,len(vals['CT',k]),262144):
                    a,b,x=(vals[t,k][offset:offset+262144].astype('float64') for t in tags)
                    ab=a-b; ax=a-x; xb=x-b
                    sums+=[a@a,b@b,ab@ab,ax@ax,xb@xb,ab@xb,(ab-ax)@(ab+ax)]
            data.append((group,n,sums));del vals
    for name,filter_fn in [('all',lambda g:True),('without_tokens',lambda g:g!='model.decoder.embed_tokens.weight'),('blocks',lambda g:'.layers.' in g),('nonblock',lambda g:'.layers.' not in g),('encoder32',lambda g:g.startswith('encoder.layers.')),('decoder32',lambda g:g.startswith('decoder.layers.'))]:
        filt=[r for r in data if filter_fn(r[0]) and r[0] in groups]
        data.append((name,sum(a[1] for a in filt),np.sum([a[2] for a in filt],axis=0)))
    records=[]
    for g,n,(a,b,ab,ax,xb,d,direct) in data:
        assert abs((ab-ax)-direct)<1e-9
        records.append(dict(group=g,n=n,adi_sq=a,v2_sq=b,ab_sq=ab,ax_sq=ax,xb_sq=xb,dot=d,advantage_sq=direct,
            AB_rel_adi=math.sqrt(ab/a),AX_rel_adi=math.sqrt(ax/a),XA_vs_V2=math.sqrt(xb/b),
            delta_cos=d/math.sqrt(xb*ab) if ab and xb else '',gap_pp=100*(math.sqrt(ab/a)-math.sqrt(ax/a)),
            nearer='XA' if direct>0 else 'V2' if direct<0 else 'tie'))
    rows('nearest.tsv',records)
    ref=next(x for x in read('adi_summary.tsv') if x['tag']=='XA')
    result=next(r for r in records if r['group']=='all')
    for k,l in [('AX_rel_adi','rel_adi'),('delta_cos','cos'),('XA_vs_V2','candidate_vs_v2')]:
        assert math.isclose(result[k],float(ref[l]),rel_tol=1e-11)
    print(result)
if __name__=='__main__':run()
