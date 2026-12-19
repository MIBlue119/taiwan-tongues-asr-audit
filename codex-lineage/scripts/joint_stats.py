"""Aggregate native tensors and fit ADI deltas against a deduplicated panel."""
from extended_cpu import tags,token
from audit_tables import read
from inventory import *
from collections import defaultdict
import itertools,math,statistics
import numpy as np
def ratio(a,b):
    return math.sqrt(a/b) if b else ''
def scopes(k):
    s=k.split('.')[1]
    yield 'all'
    yield s
    if '.embed_' in k:
        yield 'embeddings'
        yield 'tokens' if k==token else 'positions'
        yield s+'_positions' if k!=token else 'decoder_tokens'
    else:yield s+'_no_embeddings'
    if '.layers.' in k:
        yield '.'.join(k.split('.')[1:4])
        yield 'blocks'
        yield s+'_blocks'
        if k.endswith('.weight') and 'norm' not in k:yield 'matrix'
    elif k!=token:yield 'other'
def total(pair,g,rs):
    def sm(field):return math.fsum(float(r[field]) for r in rs)
    n=sum(int(r['n']) for r in rs)
    a,b,d,s,B,x,y=[sm(f) for f in ('left_delta_sq','right_delta_sq','delta_dot','diff_sq','base_sq','left_sq','right_sq')]
    eq=sum(int(r['eq']) for r in rs)
    return dict(scope=g,left=pair[0],right=pair[1],tensors=len(rs),n=n,eq=eq,identical=sum(r['eq']==r['n'] for r in rs),
        native_bit_identical=int(all(r['same_bits_native']=='1' for r in rs)),f32_bit_identical=int(all(r['same_bits_f32']=='1' for r in rs)),
        rel_left=ratio(s,x),rel_right=ratio(s,y),rel_base=ratio(s,B),left_vs_v2=ratio(a,B),right_vs_v2=ratio(b,B),cos=d/math.sqrt(a*b) if a and b else '',
        left_delta_sq=a,right_delta_sq=b,delta_dot=d,diff_sq=s,base_sq=B,left_sq=x,right_sq=y,
        eq_after_fp16=int(sm('eq_after_fp16')) if 'HF' in pair else '',
        rel_adi_after_fp16=ratio(sm('diff_sq_fp16'),x if pair[0]=='HF' else y) if 'HF' in pair else '')
def run():
    cache={x['tag']:x for x in read('cache.tsv')}
    pairdata=defaultdict(list)
    for r in read('joint_tensors.tsv'):pairdata[r['left'],r['right']].append(r)
    assert len(pairdata)==78
    metrics={}; highlights=[]; near=[]; full=[]
    for pair,rs in pairdata.items():
        i,j=pair
        assert len(rs)==len(set(r['tensor'] for r in rs))==1259
        assert sum(int(r['n']) for r in rs)==1543304960
        groups=defaultdict(list)
        for r in rs:
            for g in scopes(r['tensor']):groups[g].append(r)
            if 'HF' in pair:
                rel=r['rel_left' if i=='HF' else 'rel_right']
                if rel and float(rel)<1e-4:near.append(dict(candidate=j if i=='HF' else i,tensor=r['tensor'],rel_adi=rel,eq=r['eq'],n=r['n'],native_bit_identical=r['same_bits_native'],f32_bit_identical=r['same_bits_f32']))
        for g,rr in groups.items():metrics[i,j,g]=total(pair,g,rr)
        r=metrics[i,j,'all']
        full.append(dict(**r,compared=1259,skipped_incompatible=0,shared_rows=min(int(cache[t]['vocab']) for t in pair),**{side+'_'+k:cache[t][k] for side,t in zip(('left','right'),pair) for k in ('vocab','indexed','extra_projection','extra_k_bias','ct_alias')}))
        if 'HF' not in pair:continue
        c=j if i=='HF' else i
        rel='rel_left' if i=='HF' else 'rel_right'
        layers=[metrics[i,j,g] for g in groups if '.layers.' in g]
        assert len(layers)==64
        lo=min(layers,key=lambda a:a[rel])
        cos=[a['cos'] for a in layers if a['cos']!='']
        highlights.append(dict(tag=c,repo=cache[c]['repo'],rel_adi=r[rel],rel_v2_denominator=r['rel_base'],candidate_vs_v2=r['right_vs_v2' if i=='HF' else 'left_vs_v2'],cos=r['cos'],
            **{f'{g}_{field}':metrics[i,j,g][key] for g in ('encoder','decoder','encoder_blocks','decoder_blocks','decoder_no_embeddings','embeddings','tokens','blocks') for field,key in [('rel_adi',rel),('cos','cos')]},
            layer_min_rel=lo[rel],min_layer=lo['scope'],layer_min_cos=min(cos,default=''),layer_median_cos=statistics.median(cos) if cos else '',layer_max_cos=max(cos,default=''),
            closest_cos_layer=max((a for a in layers if a['cos']!=''),key=lambda a:a['cos'],default={'scope':''})['scope'],
            equal_layers=sum(a['eq']==a['n'] for a in layers),same_native_bits_layers=sum(a['native_bit_identical'] for a in layers),near_layers=sum(a[rel]<1e-4 for a in layers),rel_adi_after_fp16=r['rel_adi_after_fp16'],
            same_tensors=r['identical'],compared=1259,skipped_incompatible=0,shared_rows=51865))
    rows('joint_pairs.tsv',full);rows('adi_summary.tsv',highlights);rows('near_tensors.tsv',near)
    rows('joint_layers.tsv',(v for (i,j,g),v in metrics.items() if '.layers.' in g))
    rows('joint_groups.tsv',(v for (i,j,g),v in metrics.items() if '.layers.' not in g))
    for a,b in [('V2','SY'),('HF','CT'),('B26','NY')]:
        u=metrics[a,b,'all'];assert u['eq']==u['n'] and u['f32_bit_identical']==1
        if a!='V2':assert u['native_bit_identical']==1
    for r in read('pairs.tsv'):
        z=metrics.get((r['left'],r['right'],'all')) or metrics[r['right'],r['left'],'all']
        for k in ('eq','n','cos','rel_base'):
            if r[k]=='':assert z[k]==''
            else:assert math.isclose(float(r[k]),z[k],rel_tol=1e-9,abs_tol=1e-12)
    def fit():
        # fit blocks, token table and the remainder as disjoint groups, plus global diagnostics
        for g in dict.fromkeys(k[2] for k in metrics):
            G={}
            for i,j in pairdata:
                z=metrics[i,j,g]
                G[i,i]=z['left_delta_sq'];G[j,j]=z['right_delta_sq']
                G[i,j]=G[j,i]=z['delta_dot']
            for names in ('TH TW B25 SH','TH TW B25 SH XA','TH TW B25 SH B26','TH TW B25 SH B26 OU XA','TH TW B25 SH B26 OU XA V1','B25','TH','TW','SH','B26','OU','XA','V1'):
                cols=names.split()
                gram=np.array([[G[a,b] for a in cols] for b in cols]);y=np.array([G['HF',t] for t in cols]);ss=G['HF','HF']
                w,_,rank,_=np.linalg.lstsq(gram,y,rcond=None)
                residual=ss-2*w@y+w@gram@w
                yield dict(scope=g,columns=','.join(cols),rank=rank,target_sq=ss,resid_sq=residual,explained=1-residual/ss if ss else '',residual_ratio=ratio(residual,ss),coefficients=','.join('%.12g'%a for a in w))
    fits=list(fit());rows('joint_fit.tsv',fits)
    def summary():
        for cols in dict.fromkeys(r['columns'] for r in fits):
            for group in ('all','blocks64','groups66','encoder32','decoder32'):
                use=[x for x in fits if x['columns']==cols and ({'all':x['scope']=='all','blocks64':'.layers.' in x['scope'],'groups66':'.layers.' in x['scope'] or x['scope'] in ('tokens','other'),'encoder32':x['scope'].startswith('encoder.layers.'),'decoder32':x['scope'].startswith('decoder.layers.')}[group])]
                target=sum(r['target_sq'] for r in use);ss=sum(r['resid_sq'] for r in use)
                assert len(use)=={'all':1,'blocks64':64,'groups66':66,'encoder32':32,'decoder32':32}[group]
                if group=='groups66':assert math.isclose(target,metrics['V2','HF','all']['right_delta_sq'])
                yield dict(columns=cols,group=group,groups=len(use),explained=1-ss/target,residual_ratio=ratio(ss,target),max_explained=max(r['explained'] for r in use),max_group=max(use,key=lambda r:r['explained'])['scope'])
    rows('joint_fit_summary.tsv',summary())
    for r in highlights:print(r['tag'],r['rel_adi'],r['cos'],r['near_layers'])
if __name__=='__main__':run()
