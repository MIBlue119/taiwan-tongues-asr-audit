"""CPU only. Split CT2 matrices into HF order. PyTorch input uses weights_only=True."""
from inventory import *
import numpy as np, math, itertools, sys, concurrent.futures as cf
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class Tensor:
    path: Path
    start: int
    shape: tuple
    dtype: str
    @property
    def end(self):return self.start+math.prod(self.shape)*(4 if self.dtype=='F32' else 2)

def load_index(tag,p):
    idx={}
    for file in sorted(p.glob('model*.safetensors')):
        for r in parse_st(file):
            t=Tensor(file,r['offset'],tuple(map(int,r['shape'].split(','))),r['dt'])
            assert t.end==t.start+r['size'] and t.dtype in ['F32','BF16','F16'] and r['key'] not in idx
            idx[r['key']]=t
    if idx:return idx
    pt=p/'pytorch_model.bin'
    if pt.exists():
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            weights=torch.load(pt, map_location='cpu', weights_only=True)
        for k,v in weights.items():
            assert v.is_contiguous()
            pos=v.untyped_storage()._checkpoint_offset+v.storage_offset()*v.element_size()
            dt={torch.float32:'F32',torch.float16:'F16',torch.bfloat16:'BF16'}[v.dtype]
            t=Tensor(pt,pos,tuple(v.shape),dt)
            assert 0<pos<t.end<=pt.stat().st_size
            idx[k]=t
        return idx
    file=p/'model.bin'
    if not file.exists():return idx
    for r in csv.DictReader((out/(tag+'.tsv')).open(),delimiter='\t'):
        if r['i']=='alias':
            assert r['key']=='decoder/projection/weight' and r['value']=='decoder/embeddings/weight'
            continue
        if not r['shape']:continue
        assert r['dt']=='4'
        shape=tuple(map(int,r['shape'].split(',')))
        parts=r['key'].split('/'); side=parts.pop(0)
        prefix='model.'+side+'.'
        if re.fullmatch(r'layer_\d+',parts[0]):prefix+='layers.'+parts.pop(0)[6:]+'.'
        sub='/'.join(parts[:-1])
        suffix={'beta':'bias','gamma':'weight','encodings':'weight'}.get(parts[-1],parts[-1])
        names={'embeddings':['embed_tokens'],'position_encodings':['embed_positions'],
               'conv1':['conv1'],'conv2':['conv2'],'layer_norm':['layer_norm'],
               'ffn/layer_norm':['final_layer_norm'],'ffn/linear_0':['fc1'],'ffn/linear_1':['fc2'],
               'attention/layer_norm':['encoder_attn_layer_norm'],
               'self_attention/layer_norm':['self_attn_layer_norm'],
               'attention/linear_0':['encoder_attn.q_proj'],
               'attention/linear_1':['encoder_attn.k_proj','encoder_attn.v_proj'],
               'attention/linear_2':['encoder_attn.out_proj'],
               'self_attention/linear_0':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],
               'self_attention/linear_1':['self_attn.out_proj']}[sub]
        assert shape[0]%len(names)==0 and math.prod(shape)*2==int(r['size'])
        for i,name in enumerate(names):
            key=prefix+name+'.'+suffix
            assert key not in idx
            idx[key]=Tensor(file,int(r['offset'])+i*int(r['size'])//len(names),
                            (shape[0]//len(names),)+shape[1:],'F16')
    return idx

def fetch(pool,selected):
    byfile=defaultdict(list)
    for slot,t in selected.items():byfile[t.path].append((slot,t))
    spans=[]
    for file,l in byfile.items():
        for slot,t in sorted(l,key=lambda z:z[1].start):
            if not spans or spans[-1][0]!=file or t.start>spans[-1][2]+65536:spans.append([file,t.start,t.end,[]])
            spans[-1][2]=max(t.end,spans[-1][2])
            spans[-1][3].append((slot,t))
    def pread(task):
        file,pos,buf=task
        with file.open('rb',buffering=0) as f:
            f.seek(pos); assert f.readinto(buf)==len(buf)
    tasks=[]; vals={}
    block=4<<20
    for file,start,end,items in spans:
        buf=memoryview(bytearray(end-start))
        tasks.extend((file,i,buf[i-start:i-start+block]) for i in range(start,end,block))
        for slot,t in items:
            vals[slot]=np.frombuffer(buf[t.start-start:t.end-start],dtype={'F32':'<f4','F16':'<f2','BF16':'<u2'}[t.dtype])
    list(pool.map(pread,tasks))
    return vals

def metrics(k,tags,vals):
    # Gram of [base, deltas...] in FP64, bounded blocks
    n=len(vals['V2',k]); m=len(tags); G=np.zeros((m,m)); equal=np.zeros((m,m),dtype='int64')
    rounded=np.zeros((m,m),dtype='int64')
    for pos in range(0,n,262144):
        x=np.empty((m,min(262144,n-pos)),dtype='float64')
        for i,t in enumerate(tags):
            a=vals[t,k][pos:pos+262144]
            x[i]=(a.astype('uint32')<<16).view('float32') if a.dtype==np.uint16 else a
        assert np.isfinite(x).all()
        for j in range(m):
            if tags[j] not in ['HF','CT','SY','B25']:q=x[j].astype('float16').astype('float64')
            else:q=x[j]
            for i in range(j):
                equal[i,j]+=np.count_nonzero(x[i]==x[j])
                if tags[i] in ['HF','CT','SY']:rounded[i,j]+=np.count_nonzero(x[i]==q)
                elif tags[j] in ['HF','CT','SY']:rounded[i,j]+=np.count_nonzero(x[j]==x[i].astype('float16').astype('float64'))
        x[1:]-=x[0]
        G+=x@x.T
    return n,G,equal,rounded
def describe(tags,n,G,E,R):
    for i,j in itertools.combinations(range(len(tags)),2):
        a=G[i,i] if i else 0.; b=G[j,j]; dot=G[i,j] if i else 0.
        norm1=G[0,0]+(a+2*G[0,i] if i else 0.)
        norm2=G[0,0]+b+2*G[0,j]
        sq=max(0.,a+b-2*dot)
        if E[i,j]==n:sq=0.
        def rel(base):return math.sqrt(sq/base) if base else ''
        yield dict(left=tags[i],right=tags[j],n=n,eq=int(E[i,j]),eq_after_fp16=int(R[i,j]) if {tags[i],tags[j]}&{'HF','CT','SY'} else '',
                   rel_left=rel(norm1),rel_right=rel(norm2),rel_base=rel(G[0,0]),delta_cos=dot/math.sqrt(a*b) if a*b else '',
                   base_sq=G[0,0],left_delta_sq=a,right_delta_sq=b,delta_dot=dot,diff_sq=sq)
def main():
    mode=sys.argv[1]; tags=sys.argv[2:]
    assert tags[0]=='V2'
    idx={t:load_index(t,p) for t,r,p in snapshots() if t in tags}
    keys=list(idx['V2'])
    if mode=='part':keys=[k for k in keys if all(k in idx[t] for t in tags)]
    if mode=='test':keys=[k for k in keys if '.layers.0.' in k or '.conv1.' in k]
    assert keys
    groups=defaultdict(list)
    for k in keys:
        for t in tags:assert idx[t][k].shape==idx['V2'][k].shape,(t,k)
        groups[k.rsplit('.',1)[0] if '.layers.' not in k else '.'.join(k.split('.')[:4])].append(k)
    if mode not in ['test','part']:
        for t in tags:assert {k for k in idx[t] if k!='proj_out.weight' and not k.endswith('.k_proj.bias')}==set(keys)
    def compute():
        with cf.ThreadPoolExecutor(int(os.getenv('READERS','14'))) as pool:
            for g,ks in groups.items():
                selected={(t,k):idx[t][k] for t in tags for k in ks}
                if 'HF' in tags and 'model.decoder.embed_tokens.weight' in ks:
                    selected['HF','proj_out.weight']=idx['HF']['proj_out.weight']
                if 'CT' in tags or 'SY' in tags:
                    for t in ('CT','SY'):
                        if t not in tags:continue
                        for k in ks:
                            if k.endswith('.k_proj.weight'):
                                key=k[:-6]+'bias'
                                selected[t,key]=idx[t][key]
                vals=fetch(pool,selected)
                if ('HF','proj_out.weight') in vals:
                    a=vals['HF','proj_out.weight']; b=vals['HF','model.decoder.embed_tokens.weight']
                    (out/'projection.tsv').write_text('n\teq\tmax_abs\n%d\t%d\t%s\n'%(len(a),np.count_nonzero(a==b),np.max(np.abs(a-b))))
                    assert np.array_equal(a,b)
                    del a,b
                for (t,k),a in vals.items():
                    if k.endswith('.k_proj.bias'):assert not np.count_nonzero(a)
                for k in ks:
                    n,G,E,R=metrics(k,tags,vals)
                    for row in describe(tags,n,G,E,R):yield dict(tensor=k,**row)
                del vals
                print(mode,g,flush=True)
    rows(mode+'_tensors.tsv',compute())
if __name__=='__main__':main()
