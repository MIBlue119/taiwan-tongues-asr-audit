"""CPU rescan of common tensors without materializing the two models. No pickle."""
from pathlib import Path
import numpy as np,hashlib,csv,json,sys
from collections import defaultdict
o=Path(__file__).resolve().parents[1];h=Path('$AUDIT_WORK/hf/hub')
tags=['openai--whisper-large-v2','adi-gov-tw--Taiwan-Tongues-ASR-CE-pretrained-v1.0']
def openmodel(t):
    repo=h/('models--'+t)
    src=repo/'snapshots'/(repo/'refs/main').read_text().strip()/'model.safetensors'
    f=src.open('rb'); n=int.from_bytes(f.read(8),'little')
    header=json.loads(f.read(n));header.pop('__metadata__')
    return f,header,n+8
b,p=map(openmodel,tags)
assert p[1].keys()-b[1].keys()=={'proj_out.weight'} and not b[1].keys()-p[1].keys()
def chunks(x,key,dtype):
    f,header,offset=x
    i,j=header[key]['data_offsets'];f.seek(offset+i)
    while i<j:
        buf=f.read(min(j-i,2**20*dtype.itemsize))
        assert buf
        yield np.frombuffer(buf,dtype=dtype).astype(np.float32)
        i+=len(buf)
def summary(k,x,y):
    d=x-y
    return [len(x),np.count_nonzero(d),np.sum(x*x,dtype='f8'),np.sum(d*d,dtype='f8'),np.max(np.abs(d)),np.count_nonzero(y.view('<u4') & 65535)]
def table(name):
    f=(o/'results'/name).open('w')
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow('key n changed base_sq delta_sq max_abs not_exact_bf16'.split());return f,w
f,w=table('weight_scan.tsv')
totals=defaultdict(lambda:np.zeros(6))
for k in sorted(b[1]):
    assert b[1][k]['shape']==p[1][k]['shape']
    assert b[1][k]['dtype']=='F32' and p[1][k]['dtype']=='F16'
    accum=np.zeros(6)
    for x,y in zip(chunks(b,k,np.dtype('<f4')),chunks(p,k,np.dtype('<f2')),strict=True):
        row=summary(k,x,y)
        mx=max(row[4],accum[4]);accum+=row;accum[4]=mx
    w.writerow([k,*accum])
    label='.'.join(k.split('.')[:4]) if '.layers.' in k else k
    for z in (label,'all'):
        a=totals[z];mx=max(a[4],accum[4]);a+=accum;a[4]=mx
f.close()
f,w=table('weight_groups.tsv')
for k in sorted(totals):w.writerow([k,*totals[k]])
f.close()
a=totals['all']
print(sys.version.split()[0],np.__version__, 'relative',np.sqrt(a[3]/a[2]),'RMS',np.sqrt(a[3]/a[0]),'not_bf16_fraction',a[5]/a[0])
print('layers moved',sum('.layers.' in k and v[1]>0 for k,v in totals.items()))
print('unchanged',[k for k,a in totals.items() if a[1]==0])
for k in ['model.decoder.embed_positions.weight','model.decoder.embed_tokens.weight']:
    def matrix(m,dtype):return np.concatenate(list(chunks(m,k,np.dtype(dtype)))).reshape(-1,1280)
    x=matrix(b,'<f4');y=matrix(p,'<f2')
    start=0 if 'positions' in k else 50364
    diff=np.linalg.norm(y[start:]-x[start:],axis=1)
    print(k,'start',start,'rows',len(diff),'moved',np.count_nonzero(diff),'median',np.median(diff),'last',diff[-1])
