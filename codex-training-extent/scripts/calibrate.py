from common import *
import numpy as np
m={r['model']:r for r in load('summary')}
r={r['model']:r for r in load('recipes')}
compare=[];fits=[];resids=[]
for k in models:compare.append({**r[k],**m[k]})
save('calibration',compare)
for target,keys in [('peak_steps',['TH','TW','SH','B25']),('hours',['B25','B26'])]:
    y=np.log([float(r[k][target]) for k in keys])
    for metric in [u for u in m['HF'] if u not in ('model','radial','residual_radial','pos_last_residual','pos_cast_nonzero')]:
        if min(float(m[k][metric]) for k in keys+['HF'])<=0:continue
        x=np.log([float(m[k][metric]) for k in keys])
        h=np.log(float(m['HF'][metric]))
        for rule in ('unit','square','free'):
            def fit(x,y):
                if rule=='free':return np.polyfit(x,y,1)
                b=1 if rule=='unit' else 2
                return b,np.mean(y-b*x)
            b,a=fit(x,y)
            err=y-(a+b*x); prediction=np.exp(a+b*h)
            loo=[]; lp=[]
            for i,k in enumerate(keys):
                lerr=''; lpred=''
                if len(keys)>2 or rule!='free':
                    bi,ai=fit(np.delete(x,i),np.delete(y,i));lerr=y[i]-ai-bi*x[i];loo.append(lerr)
                    lpred=np.exp(ai+bi*h);lp.append(lpred)
                resids.append(dict(target=target,metric=metric,fit=rule,model=k,actual=np.exp(y[i]),predicted=np.exp(y[i]-err[i]),log_residual=err[i],factor=np.exp(err[i]),loo_log_residual=lerr,loo_adi=lpred))
            # Envelope of transfers anchoring each observed pair at the fitted slope.
            proxies=prediction*np.exp(err)
            fits.append(dict(target=target,metric=metric,fit=rule,n=len(x),levels=len(set(y)),df=len(y)-(2 if rule=='free' else 1),slope=b,log_intercept=a,rms_log=np.sqrt(np.mean(err**2)),max_loo_factor=np.exp(max(map(abs,loo))) if loo else '',adi=prediction,anchor_low=min(proxies),anchor_high=max(proxies),ratio=max(proxies)/min(proxies),loo_min=min(lp) if lp else '',loo_max=max(lp) if lp else '',adi_outside=not min(x)<=h<=max(x)))
save('fits',fits);save('residuals',resids)
grid=[]
for f in fits:
    if f['target']!='peak_steps' or f['metric']!='all' or f['fit']=='free':continue
    for bound in ['anchor_low','adi','anchor_high']:
        for sec in [2,5,10]:
            for bs in [4,16]:
                for epochs in [1,3,10]:
                    t=f[bound]/1e-5
                    grid.append(dict(fit=f['fit'],point=bound,P=f[bound],peak=1e-5,steps=t,mean_s=sec,B=bs,epochs=epochs,exposure=t*sec*bs/3600,hours=t*sec*bs/(3600*epochs)))
save('sensitivity',grid)
def ext(tag,x):
    return dict(scope=tag,n=len(x),low=min(x),high=max(x),fold=max(x)/min(x))
envelopes=[ext('linear_steps',[g['steps'] for g in grid if g['fit']=='unit' and g['mean_s']==5 and g['B']==4 and g['epochs']==1 and g['point']!='adi']),ext('linear_h_grid',[g['hours'] for g in grid if g['fit']=='unit']),ext('both_h_grid',[g['hours'] for g in grid]),ext('all_P',[f[z] for f in fits for z in ['anchor_low','anchor_high'] if f['metric']=='all' and f['fit']!='free' and f['target']=='peak_steps']),ext('TH_TW_SH_R',[float(m[k]['all']) for k in ['TH','TW','SH']])]
save('envelopes',envelopes)
