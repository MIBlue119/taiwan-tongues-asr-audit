"""Read only pinned HF snapshots. No imports from model repositories."""
from pathlib import Path
import csv, json, os, hashlib, struct, collections, re
out=Path(os.getenv('RESULTS',Path(__file__).resolve().parents[1]/'results'))
out.mkdir(parents=True,exist_ok=True)
hub=Path(os.environ['HF_HOME'])/'hub'
def rows(name,records):
    with (out/name).open('w',newline='') as f:
        it=iter(records)
        first=next(it)
        w=csv.DictWriter(f,first.keys(),delimiter='\t',lineterminator='\n')
        w.writeheader(); w.writerow(first); w.writerows(it)
def snapshots():
    for line in (Path(__file__).parent/'pins.tsv').read_text().splitlines():
        tag,repo,rev=line.split()
        yield tag,repo,hub/('models--'+repo.replace('/','--'))/'snapshots'/rev
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(b):return sha(json.dumps(b,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def inventory():
    files=[]; info={}; cards={}; tokens={}; data={}
    for tag,repo,p in snapshots():
        data[tag]={}
        for path in sorted(p.glob('*')):
            if not path.is_file():continue
            size=path.stat().st_size
            key=Path(os.readlink(path)).name if path.is_symlink() else ''
            content=path.read_bytes() if size<16000000 else None
            files.append(dict(tag=tag,repo=repo,revision=p.name,file=path.name,bytes=size,cache_blob=key,sha256_small=sha(content) if content else ''))
            if path.suffix=='.json' and content:data[tag][path.name]=json.loads(content)
            if path.name=='README.md':cards[tag]=content.decode()
        print(tag,flush=True)
    rows('inventory.tsv',files)
    def vocab(x):
        if 'vocabulary.json' in x: return {v:i for i,v in enumerate(x['vocabulary.json'])}
        z=x.get('tokenizer.json',{})
        return {**x.get('vocab.json',z.get('model',{}).get('vocab',{})),**x.get('added_tokens.json',{}),**{r['content']:r['id'] for r in z.get('added_tokens',[])}}
    ref=vocab(data['V2'])
    for tag,x in data.items():
        conf=x.get('config.json',{}); g=x.get('generation_config.json',{})
        v=vocab(x); tok=x.get('tokenizer.json',{})
        change=[(t,i,ref.get(t)) for t,i in v.items() if ref.get(t)!=i]
        miss=set(ref)-set(v)
        info[tag]=dict(config=conf,generation=g,preprocessor={k:w for k,w in x.get('preprocessor_config.json',{}).items() if k!='mel_filters'},
            tokenizer_class=x.get('tokenizer_config.json',{}).get('tokenizer_class'),size=len(v),mapping_sha256=canon(v),
            decoded_tokenizer_items=len(tok.get('added_tokens',[])),tokenizer_json_matches_vocab=(vocab({'tokenizer.json':tok})==v) if tok else None,
            changed_count=len(change),examples=change[:10],missing_count=len(miss),missing_examples=sorted(miss)[:10],
            sample={t:v.get('<|'+t+'|>') for t in 'endoftext startoftranscript zh en nan hak yue transcribe translate notimestamps'.split()},
            lang_diff={k:i for k,i in g.get('lang_to_id',{}).items() if data['V2']['generation_config.json']['lang_to_id'].get(k)!=i})
    (out/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    def lines(c):return {l.strip() for l in c.splitlines() if len(l.strip())>=30}
    rows('cards.tsv',(dict(target=a,other=b,lines_target=len(lines(cards[a])),lines_other=len(lines(c)),shared=len(lines(cards[a])&lines(c))) for a in ['HF','CT'] for b,c in cards.items() if a!=b))
def parse_ct(path):
    with path.open('rb') as f:
        def get(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():return f.read(get('H')).rstrip(b'\0').decode()
        version=get('I'); spec=string(); rev=get('I'); n=get('I')
        assert (version,spec,rev)==(6,'WhisperSpec',3)
        for i in range(n):
            k=string(); shape=[get('I') for _ in range(get('B'))]; dt=get('B'); size=get('I')
            pos=f.tell()
            yield dict(i=i,key=k,shape=','.join(map(str,shape)),dt=dt,size=size,offset=pos,value=f.read(size).hex() if size<=16 else '')
            f.seek(pos+size)
        for _ in range(get('I')):
            alias=string(); target=string()
            yield dict(i='alias',key=alias,shape='',dt='',size=0,offset=0,value=target)
        assert f.tell()==path.stat().st_size
def parse_st(path):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
        for k,o in h.items():
            if k=='__metadata__':continue
            start,end=o['data_offsets']
            yield dict(key=k,shape=','.join(map(str,o['shape'])),dt=o['dtype'],size=end-start,offset=start+n+8)
if __name__=='__main__':
    import sys
    if 'metadata' in sys.argv:inventory()
    for tag,repo,p in snapshots():
        if tag in sys.argv:
            a=p/'model.bin'; b=p/'model.safetensors'
            if a.exists():rows(tag+'.tsv',parse_ct(a))
            if b.exists():rows(tag+'.tsv',parse_st(b))
