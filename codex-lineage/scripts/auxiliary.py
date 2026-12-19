"""Inspect zipped training arguments as pickle opcodes ONLY. No object reconstruction."""
from inventory import *
import pickletools,zipfile
def training_args():
    t,repo,p=next(x for x in snapshots() if x[0]=='NY')
    f=p/'training_args.bin'
    assert f.stat().st_size<1000000
    digest=sha(f.read_bytes())
    assert digest==Path(os.readlink(f)).name
    with zipfile.ZipFile(f) as z:
        members=[i for i in z.infolist() if i.filename.endswith('/data.pkl')]
        assert len(members)==1 and members[0].file_size<1000000
        buf=z.read(members[0])
    ops=list(pickletools.genops(buf))
    fields='do_train do_eval per_device_train_batch_size per_device_eval_batch_size gradient_accumulation_steps learning_rate weight_decay num_train_epochs max_steps warmup_steps warmup_ratio seed fp16 bf16 gradient_checkpointing eval_steps save_steps logging_steps label_smoothing_factor dataloader_num_workers load_best_model_at_end'.split()
    for i,(op,k,pos) in enumerate(ops):
        if op.name not in ('BINUNICODE','SHORT_BINUNICODE') or k not in fields:continue
        j=i+1
        while ops[j][0].name in ('MEMOIZE','BINPUT','LONG_BINPUT'):j+=1
        code,arg,at=ops[j]
        if code.name in ('NEWFALSE','NEWTRUE'):arg=(code.name=='NEWTRUE')
        elif code.name not in ('BINFLOAT','BININT','BININT1','BININT2'):continue
        yield dict(repo=repo,revision=p.name,sha256=digest,member_hash=sha(buf),field=k,key_pos=pos,value_pos=at,opcode=code.name,value=arg)
def main():
    rows('training_args.tsv',training_args())
    meta=json.loads((out/'metadata.json').read_text())
    inv={}; side=[]
    for r in csv.DictReader((out/'inventory.tsv').open(),delimiter='\t'):
        inv[r['tag'],r['file']]=r['sha256_small'] or r['cache_blob']
    for l,r in [('B26','NY'),('CT','OU'),('CT','XA'),('CT','SY')]:
        for f in sorted({key for t,key in inv if t in (l,r)}):
            a=inv.get((l,f),''); b=inv.get((r,f),'')
            side.append(dict(left=l,right=r,file=f,left_hash=a,right_hash=b,same_file=int(a==b) if a and b else ''))
    rows('aux_files.tsv',side)
    def config():
        for t,m in meta.items():
            a=m['config']; ct=meta['CT']['config']
            yield dict(tag=t,stored_ids=m['size'],changed=m['changed_count'],missing=m['missing_count'],mapping_sha256=m['mapping_sha256'],same_map_v2=m['mapping_sha256']==meta['V2']['mapping_sha256'],CT2_config_diff_vs_CT=','.join(k for k in sorted(set(a)|set(ct)) if a.get(k)!=ct.get(k)) if t in ('OU','XA','SY','CT') else 'n/a',lang_ids=len(a.get('lang_ids',[])) if 'lang_ids' in a else '',suppress_ids=len(a.get('suppress_ids',[])) if 'suppress_ids' in a else '')
    rows('fingerprints.tsv',config())
if __name__=='__main__':main()
