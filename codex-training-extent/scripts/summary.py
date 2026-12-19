from common import *
import numpy as np,math
def spread(x):
    return dict(zip(['min','q25','median','q75','max'],np.percentile(x,[0,25,50,75,100])))
def total(rs,c):return math.fsum(float(r[c]) for r in rs)
def aggregate(k,name,rs):
    a=total(rs,'base2');d=total(rs,'delta2');dot=total(rs,'dot')
    return dict(model=k,scope=name,tensors=len(rs),unchanged=sum(int(r['count'])==int(r['equal']) for r in rs),n=int(total(rs,'count')),equal=int(total(rs,'equal')),base_norm=a**.5,delta_norm=d**.5,relative=(d/a)**.5 if a else '',radial=dot/a if a else '',norm_change=((a+d+2*dot)/a)**.5-1 if a else '',max_abs=max(float(r['max_abs']) for r in rs))
allstats=[];layers=[];summary=[];dist=[];q=load('q_projection');pos=load('positions_control')
for k in models:
    rs=load('tensors_'+k);sp=load('spectrum_'+k)
    scopes={'all':rs,'blocks':[r for r in rs if r['layer']]}
    for col in ('group','category'):
        for g in sorted(set(r[col] for r in rs)):scopes[g]=[r for r in rs if r[col]==g]
    agg={g:aggregate(k,g,v) for g,v in scopes.items()}
    allstats.extend(agg.values())
    metrics={g:agg[g]['relative'] for g in ['all','blocks','encoder','decoder','token','LN_weight','LN_bias','bias']}
    for side in ['encoder','decoder']:
        ls=[]
        for j in range(32):
            n=f'{side}.layers.{j}'
            rec=aggregate(k,n,[r for r in rs if r['layer']==n])
            ls.append(rec['relative']);layers.append(rec)
        dist.append(dict(model=k,side=side,metric='relative',n=len(ls),**spread(ls)))
        metrics[side+'_median']=np.median(ls)
    for side in ['encoder','decoder','both']:
        spectra=[r for r in sp if r['layer'] and (side=='both' or r['group']==side)]
        for var in ['stable','entropy_energy','r90','e1','e8','e32','e128']:
            x=[float(r[var]) for r in spectra]
            dist.append(dict(model=k,side=side,metric=var,n=len(x),**spread(x)))
            if side=='both':metrics[var]=np.median(x)
        for var in ['radial','residual_radial','remaining']:
            x=[float(r[var]) for r in q if r['model']==k and (side=='both' or side==r['side'])]
            dist.append(dict(model=k,side=side,metric=var,n=len(x),**spread(x)))
            if side=='both':metrics[var]=np.median(x)
    tail=load('tail_'+k)[0]
    metrics.update({v:float(tail[v]) for v in tail if v not in ['model','tied','n']})
    metrics['token_median']=np.median(np.loadtxt(OUT/f'rows_{k}.tsv',skiprows=1)[:,1])
    metrics['pos_cast_nonzero']=sum(float(r['cast_delta'])>0 for r in pos if r['model']==k)
    metrics['pos_last_residual']=float([r for r in pos if r['model']==k][-1]['residual'])
    metrics['ln_share']=sum(agg[g]['delta_norm']**2 for g in ('LN_weight','LN_bias'))/agg['all']['delta_norm']**2
    metrics['enc_share']=agg['encoder']['delta_norm']**2/agg['all']['delta_norm']**2
    metrics['dec_share']=agg['decoder']['delta_norm']**2/agg['all']['delta_norm']**2
    metrics['token_share']=agg['token']['delta_norm']**2/agg['all']['delta_norm']**2
    metrics['p999_ratio']=metrics['p99.9']/metrics['p50']
    summary.append(dict(model=k,**metrics))
save('components',allstats);save('layers',layers);save('summary',summary);save('spread',dist)
