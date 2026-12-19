from common import *
import numpy as np, math, json, torch, re
from safetensors import safe_open
from scipy.stats import rankdata
def side_stats():
    for side in ['encoder','decoder']:
        a=[r for r in load('cast') if r['name'].split('.')[1]==side]
        n=sum(int(r['n']) for r in a);eq=sum(int(r['B25_eq_bf16']) for r in a)
        yield dict(side=side,tensors=len(a),n=n,same=eq,frac=eq/n,delta2=sum(float(r['B25_vs_bf16_delta2']) for r in a))
save('cast_sides',side_stats())
assert load('cast_sides')[0]['frac']=='1.0'
ref=load('prior_checks')
summary={r['model']:r for r in load('summary')}
checks=[];mx=[]
for k in models:
    rs=load('tensors_'+k)
    sp=load('spectrum_'+k)
    assert len(rs)==1259 and len(set(r['name'] for r in rs))==1259
    assert len(sp)==517 and sum(bool(r['layer']) for r in sp)==512
    assert all(0<=float(r['e1'])<=float(r['e8'])<=float(r['e32'])<=float(r['e128'])<=1.000001 for r in sp)
    assert len([r for r in load('layers') if r['model']==k and float(r['relative'])>0])==64
    refrow=next(r for r in ref if (r['left'],r['right'])==(rs[0]['base'],k))
    diff=abs(float(refrow['diff_sq'])-sum(float(r['delta2']) for r in rs))/float(refrow['diff_sq'])
    assert diff<1e-6 and int(refrow['eq'])==sum(int(r['equal']) for r in rs)
    emb=next(r for r in rs if r['group']=='token')
    x=np.loadtxt(OUT/('rows_'+k+'.tsv'),skiprows=1)
    assert len(x)==51865
    err=abs(np.dot(x[:,1],x[:,1])/float(emb['delta2'])-1)
    assert err<1e-6
    checks.append(dict(model=k,tensors=len(rs),spectra=len(sp),layers=64,prior_delta2_relative_error=diff,embedding_energy_relative_error=err,eq_matches=True))
    v=max(rs,key=lambda r:float(r['max_abs']))
    mx.append(dict(model=k,tensor=v['name'],idx=v['idx'],token_id=int(v['idx'])//1280 if v==emb else '',delta=v['max_abs'],x=v['x'],y=v['y']))
save('maxima',mx);save('checks',checks)
with safe_open(path('HF')/'model.safetensors',framework='pt') as y,safe_open(path('V2')/'model.safetensors',framework='pt') as x:
    assert torch.equal(y.get_tensor('proj_out.weight'),y.get_tensor('model.decoder.embed_tokens.weight'))
    sample=[]
    for side in ['encoder','decoder']:
        for j in [0,15,31]:
            n=f'model.{side}.layers.{j}.self_attn.q_proj.weight'
            r=next(r for r in load('spectrum_HF') if r['name']==n)
            d=y.get_tensor(n).double()-x.get_tensor(n).double()
            sv=torch.linalg.svdvals(d)
            stable=float(sv.square().sum()/sv[0]**2)
            error=abs(stable/float(r['stable'])-1)
            assert error<1e-4
            sample.append(dict(name=n,stable_fp64=stable,stable_fp32=r['stable'],relative_error=error))
    save('svd_check',sample)
    n='model.decoder.embed_positions.weight'
    last=y.get_tensor(n)[-1].double();base=x.get_tensor(n)[-1].double()
    residual=(last-base*(base@last)/(base@base)).norm().item()
    # If last came only from contraction + FP16 rounding, bound rounding by observed adjacent spacing.
    a=last.half()
    rounding=max((torch.nextafter(a,torch.full_like(a,t)).double()-last).abs().norm().item() for t in [-math.inf,math.inf])
    assert residual>rounding
    save('last_position',[dict(index=len(y.get_tensor(n))-1,residual=residual,conservative_rounding=rounding)])
demos=np.loadtxt(OUT/'demo_counts.tsv',skiprows=1,dtype=int)[:,1:]
v=load('tokens')
assert len(v)==51865
for i,l in enumerate(langs):
    for j,case in enumerate(['raw','lower']):
        z=demos[:,i*2+j]
        s=next(r for r in load('demo_stats') if r['lang']==l and r['mode']==case)
        assert int(s['tokens'])==z.sum() and (z>0).sum()==int(s['types'])
        for scope,ix in [('ordinary',np.arange(len(v))<50257),('seen',z>0)]:
            r=next(r for r in load('correlations') if r['case']==case and r['lang']==l and r['scope']==scope)
            for k in ('HF','SYN','B26'):
                corr=np.corrcoef(rankdata(z[ix]),rankdata(np.array([float(e[k]) for e in v])[ix]))[0,1]
                assert abs(corr-float(r[k]))<1e-8
assert np.all(demos[json.loads(load('control')[0]['labels'])[0][3:-1]]==0)
for r in load('fits'):
    if r['metric']=='all' and r['fit']=='unit':
        vals=[float(row[r['target']])*float(summary['HF']['all'])/float(row['all']) for row in load('calibration') if row[r['target']]]
        assert np.allclose([min(vals),np.exp(np.mean(np.log(vals))),max(vals)],[float(r[key]) for key in ['anchor_low','adi','anchor_high']])
assert all(float(r['required'])<=float(r['capacity']) if r['compatible']=='True' else float(r['required'])>float(r['capacity']) for r in load('adam_bounds'))
assert not any((path('HF')/name).exists() for name in ['training_args.bin','trainer_state.json','optimizer.pt'])
save('validation',[dict(check=key,result='PASS') for key in ['base_difference_vs_lineage','tied_projection','spectra_energy_order','FP64_SVD_subset','last_position_not_scalar_decay','token_energy','demo_frequencies','rank_correlations','synthetic_label_disjointness','unit_transfer','adam_boundary','HF_training_files_absent']])
