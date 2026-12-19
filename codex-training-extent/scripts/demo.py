from common import *
from tokenizers import Tokenizer
import hashlib, numpy as np, collections, json
tok=Tokenizer.from_file(str(path('HF')/'tokenizer.json'))
vocab=tok.get_vocab()
assert vocab==Tokenizer.from_file(str(path('V2')/'tokenizer.json')).get_vocab()
assert len(vocab)==51865
rows=[]; stats=[]; chars=collections.Counter()
counts={}
revisions={'zhtw': 'ae716234c7188e2b87431b7c1a8a18036819b334', 'en': 'c4419abb693bc73f376853e1b407dc51e8b60304', 'hokkien': 'bd6f66281acd082d26cd5e40f8d6289e2adf40d1', 'hakka': 'dc02f48233f7067951557f2ac4e192f8b176f247'}
for l in langs:
    p=HUB/f'datasets--adi-gov-tw--Taiwan-Tongues-ASR-CE-dataset-{l}-sample'
    rev=revisions[l]
    f=p/'snapshots'/rev/'train.tsv'
    with open(f,newline='',encoding='utf-8-sig') as fp:
        raw=list(csv.DictReader(fp,delimiter='\t',quoting=csv.QUOTE_NONE))
    assert all(None not in r and r['sentence']!=None for r in raw)
    xs=[r['sentence'] for r in raw]
    for s in xs:chars.update(s)
    for case,ss in [('raw',xs),('lower',[s.lower() for s in xs])]:
        n=np.zeros(len(vocab),dtype=int)
        for i in range(0,len(ss),1024):
            ids=[j for e in tok.encode_batch(ss[i:i+1024],add_special_tokens=False) for j in e.ids]
            n+=np.bincount(ids,minlength=len(n))
        counts[l+'_'+case]=n
        stats.append(dict(lang=l,mode=case,revision=rev,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            n=len(xs),unique_texts=len(set(ss)),tokens=n.sum(),types=(n>0).sum(),special=n[50257:].sum()))
save('demo_stats',stats)
save('demo_counts',(dict(id=i,**{k:v[i] for k,v in counts.items()}) for i in range(len(vocab))))
save('demo_chars',({'codepoint':ord(c),'count':n} for c,n in sorted(chars.items())))
