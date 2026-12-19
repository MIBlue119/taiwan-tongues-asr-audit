from common import *
import numpy as np, math,re
from functools import lru_cache
cfg=(UP/'train.sh').read_text()
def arg(key):return float(re.search('--'+key+'="([0-9.e-]+)"',cfg)[1])
T=int(arg('max_steps')); B=int(arg('per_device_train_batch_size')*arg('gradient_accumulation_steps'))
eta=arg('learning_rate');warm=int(arg('warmup_steps'));dur=arg('max_duration_in_seconds')
r=max(load('tensors_HF'),key=lambda r:float(r['outward']))
a=.9;b=.999
def error(z):
    v=np.float16(float(z))
    return max(abs(float(np.nextafter(v,w))-float(v)) for w in [np.float16(np.inf),np.float16(-np.inf)])/2
# Actual base is exactly representable in FP16. Only endpoint assumed rounded once.
d=float(r['outward'])-error(r['y_out'])
C=(1-a)/math.sqrt((1-b)*(1-a*a/b))
assert b>=2*a-a*a and a*a<b
def capacity(t,rule):
    j=np.arange(1,t+1,dtype=float)
    c=C*np.sqrt((1-b**j)*(1-(a*a/b)**j))/(1-a**j)
    rates=eta*np.ones(t) if rule=='cap' else eta*np.minimum((j-1)/warm,(t-j+1)/max(t-warm,1))
    return rates.sum(),rates@c
rows=[]
for rule in ('cap','warm_linear'):
    lower=next(t for t in range(1,T+1) if capacity(t,rule)[1]>=d)
    for t in [lower-1,lower,T]:
        area,cap=capacity(t,rule)
        rows.append(dict(rule=rule,t=t,lr=eta,warmup=warm if rule!='cap' else 0,beta1=a,beta2=b,coordinate=r['name'],index=r['idx_out'],x=r['x_out'],y=r['y_out'],outward=r['outward'],rounding_allowance=error(r['y_out']),required=d,C=C,min_area=d/C,loose_min_t=math.ceil(d/C/eta),area=area,capacity=cap,compatible=cap>=d,first_t=lower))
save('adam_bounds',rows)
sc=[]
def scenario(s,t,batch,seconds,repeats):
    sc.append(dict(scenario=s,steps=t,batch=batch,seconds=seconds,draws=t*batch,exposure_h=t*batch*seconds/3600,repetitions=repeats,equivalent_h=t*batch*seconds/(repeats*3600)))
for secs in [2,5,10,dur]:scenario('script' if secs!=dur else 'script_strict_ceiling',T,B,secs,1)
for e in [1,100]:scenario('same_exposure',180000,4,5,e)
save('scenarios',sc)
save('hardware',[dict(source='README.md:104,106; train.sh:48-65',vram_GB=40,audio_h=200,wall_h=72,ratio=200/72,draws=T*B,required_mean_s=200*3600/(T*B),max_duration=dur)])
