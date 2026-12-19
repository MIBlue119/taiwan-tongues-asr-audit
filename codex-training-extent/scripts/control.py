"""CPU negative control. A single AdamW step on a synthetic sequence, tied embedding only."""
from common import *
import numpy as np, torch as t
from transformers import WhisperConfig, WhisperForConditionalGeneration
from safetensors import safe_open
t.manual_seed(925)
cfg=WhisperConfig.from_json_file(str(path('V2')/'config.json'))
with t.device('meta'):
    net=WhisperForConditionalGeneration(cfg)
with safe_open(path('V2')/'model.safetensors',framework='pt',device='cpu') as s:
    state={n:s.get_tensor(n) for n in s.keys()}
    state['proj_out.weight']=state['model.decoder.embed_tokens.weight']
    net.load_state_dict(state,assign=True)
# clone before training, never write to mmap
emb=net.model.decoder.embed_tokens
emb.weight=t.nn.Parameter(emb.weight.detach().clone())
net.proj_out.weight=emb.weight
net.requires_grad_(False).eval()
emb.weight.requires_grad_(True)
counts=np.loadtxt(OUT/'demo_counts.tsv',skiprows=1,dtype=int)
ids=np.random.default_rng(925).choice(np.flatnonzero(counts[:50257,1:].sum(1)==0),8,replace=False).tolist()
labels=t.tensor([[50263,50359,50363]+ids+[50257]])
features=t.randn(1,80,3000)*.15-.4
out=net(input_features=features,labels=labels,use_cache=False)
out.loss.backward()
# first Adam step after bias correction with zero decay
with t.no_grad():
    g=emb.weight.grad
    delta=emb.weight-1e-5*g/(g.abs()+1e-8)-emb.weight
    # Compute the same directional statistic on the negative control.
    import regex as re
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(path('HF')/'tokenizer.json'))
    mask=t.tensor([not re.fullmatch(r'\p{Han}+',tok.decode([i],skip_special_tokens=False).strip()) for i in range(50257)])
    a=delta[:50257][mask].mean(0)
    cos=(delta@a)/(delta.norm(dim=1)*a.norm()).clamp_min(1e-20)
    np.savetxt(OUT/'syn_cos.tsv',cos.numpy(),header='cos_nonHan',comments='',fmt='%.9g')
    norms=delta.norm(dim=1,dtype=t.float64).numpy()
    np.savetxt(OUT/'rows_SYN.tsv',np.column_stack([np.arange(len(norms)),norms]),fmt=['%d','%.10g'],delimiter='\t',header='id\tdelta',comments='')
    save('control',[dict(seed=925,steps=1,lr=1e-5,epsilon=1e-8,labels=labels.tolist(),loss=out.loss.item(),
      nonzero=(norms>0).sum(),ordinary_overlap=counts[ids,1:].sum(),mean_mel=-.4,sd_mel=.15)])
