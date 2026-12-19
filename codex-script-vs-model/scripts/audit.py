"""Read-only audit, Python 3.10+. Run after roundtrip.py and save_probe.py. No upstream imports."""
import csv, io, re, math, json, hashlib, subprocess as sp, os, struct
from pathlib import Path
from collections import Counter
from datetime import datetime,timedelta,timezone
o=Path(__file__).resolve().parents[1]
a=o.parent
r=Path('$SCRATCH/upstream')
h=Path('$AUDIT_WORK/hf/hub')
out=o/'results'
out.mkdir(exist_ok=True)
def git(*args):
    return sp.check_output(['git','-C',str(r),*args]).decode()
def dump(f,cols,rows):
    with (out/f).open('w',encoding='utf-8',newline='') as s:
        w=csv.writer(s,delimiter='\t',lineterminator='\n')
        w.writerow(cols.split());w.writerows(rows)
def sha(x):return hashlib.sha256(x).hexdigest()
def load(p):return json.loads(p.read_bytes())
def snap(x):
    return x/'snapshots'/(x/'refs/main').read_text().strip()
projects={'B':'openai--whisper-large-v2','P':'adi-gov-tw--Taiwan-Tongues-ASR-CE-pretrained-v1.0','C':'adi-gov-tw--Taiwan-Tongues-ASR-CE-v1.0'}
b,p,c=[snap(h/('models--'+name)) for name in projects.values()]
assert p.name=='44a55e62fef44a5508ad146ca6120e850a98ecaf'
assert b.name=='ae4642769ce2ad8fc292556ccea8e901f1530655'
assert c.name=='377a5ad846a925b37caea7e4f3973181b76671d0'
revs=['506bc68','0c28344','294334c','0429c1e','c4b2c27']
names='train_asr.py run.sh train.sh train.bat requirements.txt setup_venv.bat setup_train_env.sh setup_train_env.bat'.split()
head=git('rev-parse','HEAD').strip()
assert head.startswith(revs[-1])
lines=[]; variants={}
for rev in git('rev-list','--all','--reverse','--topo-order').splitlines():
    files=git('ls-tree',rev,'--',*names).splitlines()
    blobs={l.split('\t')[1]:l.split()[2] for l in files}
    sig=tuple(blobs.get(n,'-') for n in names)
    lines.append([rev,*git('show','-s','--format=%aI%x09%cI%x09%s',rev).strip().split('\t'),variants.setdefault(sig,rev[:7]),*sig])
assert len(variants)==5
dump('history.tsv','commit author_date commit_date subject first_tree '+ ' '.join(names),lines)
with (out/'git_log.txt').open('w') as s:
    print('shallow',git('rev-parse','--is-shallow-repository').strip(),'commits',len(lines),'refs',git('show-ref').strip(),file=s)
    for f in names:
        print(f,git('log','--follow','--format=%h %cI %s',head,'--',f).strip(),file=s)
anchors=[]
for rev in revs:
    for f in names:
        if not git('ls-tree',rev,'--',f).strip():continue
        for i,l in enumerate(git('show',rev+':'+f).splitlines(),1):
            if re.search(r'apply_spec_augment|config\.update|suppress_tokens|forced_decoder_ids|\.use_cache|set_prefix_tokens|\.lower\(|save_pretrained|trainer\.|processing_class|\.load\("cer"|raw_datasets\["(train|eval)"\] = |token=|dtype=|check_min_version|freeze_encoder|isinstance\(batch|^\s*--|^transformers|pip install (transformers|-r)',l):
                anchors.append([rev,f,i,l.strip()])
dump('anchors.tsv','commit file line source',anchors)
sample=[]
for rev in revs:
    for ds in ['train_ds_01','train_ds_02']:
        for split in ('train','validated'):
            file=f'sample_corpus/{ds}/{split}.tsv'
            raw=git('show',rev+':'+file)
            for i,row in enumerate(csv.DictReader(io.StringIO(raw),delimiter='\t'),2):
                s=row['sentence'].lower()
                sample.append([rev,file,i,row['sentence'],s,len(s.encode()),len(s.encode())+4,'retained' if rev in revs[3:] or ds.endswith('02') else 'overwritten'])
dump('corpus.tsv','commit path line sentence lower bytes label_upper_bound default',sample)
trees=[];cache=[];hashes=[];weights=[]
for tag,repo in projects.items():
    d=h/('models--'+repo)
    for f in sorted(snap(d).iterdir()):
        if f.suffix in ['.json','.txt','.md']:
            x=f.read_bytes()
            ordered=canon='-'
            if f.suffix=='.json':
                val=json.loads(x)
                ordered=list(val)==sorted(val) if isinstance(val,dict) else '-'
                canon=x==(json.dumps(val,indent=2,sort_keys=True)+'\n').encode()
            hashes.append([tag,f.name,len(x),sha(x),ordered,canon])
    if tag=='B':continue
    meta=a/'forensics/results'/('repo_metadata__'+repo.replace('--','__')+'.json')
    m=load(meta)
    assert m['sha']==snap(d).name
    for item in reversed(m['commits']):
        lines=meta.read_text().splitlines()
        line=next(i for i,l in enumerate(lines,1) if '"id": "'+item['id']+'"' in l)
        files=item['tree']
        trees.append([tag,item['id'],datetime.fromisoformat(item['date'].replace('Z','+00:00')).astimezone(timezone(timedelta(hours=8))).isoformat(),item['title'],','.join(f['path'] for f in files),','.join(f['lfs_sha256'] for f in files if f['lfs_sha256']),meta.name+':'+str(line)])
for d in sorted(h.glob('models--*')):
    refs=','.join(str(x.relative_to(d))+'='+x.read_text().strip() for x in sorted((d/'refs').rglob('*')) if x.is_file())
    for s in sorted((d/'snapshots').glob('*')):
        cache.append([d.name,refs,s.name,','.join(sorted(str(x.relative_to(s)) for x in s.rglob('*') if x.is_file()))])
dump('trees.tsv','tag commit taipei title files weight_LFS source',trees)
dump('cache.tsv','repo refs snapshot cached_files',cache)
dump('hashes.tsv','tag file bytes SHA256 sorted_top_keys indent2_sorted_LF',hashes)
for tag,s in [('B',b),('P',p)]:
    with (s/'model.safetensors').open('rb') as fp:
        size=int.from_bytes(fp.read(8),'little')
        header=json.loads(fp.read(size));meta=header.pop('__metadata__')
        for k in ['model.decoder.embed_tokens.weight','proj_out.weight','model.decoder.embed_positions.weight','model.encoder.embed_positions.weight']:
            if k not in header:
                weights.append([tag,len(header),str(meta),str(Counter(x['dtype'] for x in header.values())),k,'-','-','-']);continue
            t=header[k];start,end=t['data_offsets'];fp.seek(8+size+start)
            weights.append([tag,len(header),str(meta),str(Counter(x['dtype'] for x in header.values())),k,t['shape'],8+size+start,sha(fp.read(end-start))])
dump('headers.tsv','tag n meta types key shape offset SHA256',weights)
g=load(p/'generation_config.json');ct=load(c/'config.json')
checks=[('alignment_heads',ct['alignment_heads']==g['alignment_heads']),('lang_ids',ct['lang_ids']==sorted(g['lang_to_id'].values())),('suppress_ids',ct['suppress_ids']==g['suppress_tokens']),('suppress_ids_begin',ct['suppress_ids_begin']==g['begin_suppress_tokens'])]
for f in ['tokenizer.json','preprocessor_config.json']:
    checks.append((f,(p/f).read_bytes()==(c/f).read_bytes()))
v=load(c/'vocabulary.json');voc=load(p/'vocab.json')|load(p/'added_tokens.json')
checks.append(('vocabulary.json (id to token)',len(v)==len(voc) and all(v[i]==k for k,i in voc.items())))
dump('ct.tsv','field equal',checks)
# Complete top-level JSON comparisons. Container hashes cover *all* nested keys/values.
missing=object()
def compact(x):
    if x is missing:return '∅'
    s=json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return s if len(s)<240 else f'{type(x).__name__}[{len(x)}] sha256={sha(s.encode())}'
def lno(path,key):
    pat=re.compile('^  '+re.escape(json.dumps(key))+':')
    return next((i for i,l in enumerate(path.read_text().splitlines(),1) if pat.match(l)),'-')
def expected(ver,f):
    folder=out/('save_'+ver)
    if f=='config.json':
        x=load(folder/'model_config.json')
        for k in ('d_model','encoder_attention_heads','decoder_attention_heads','encoder_ffn_dim','decoder_ffn_dim','decoder_layers','encoder_layers','num_hidden_layers'):
            if k in x:x[k]=load(b/f)[k]
        return x
    if f=='generation_config.json': return load(folder/('model_'+f))
    return load(folder/f) if (folder/f).exists() else {}
keys=[]
for f in ('config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json','special_tokens_map.json','tokenizer.json'):
    base,rel=load(b/f),load(p/f)
    near=expected('4.37.2',f)
    early=expected('4.35.2',f)
    modern=expected('5.15.0',f)
    middle=expected('4.44.0',f)
    for k in sorted(set(base)|set(rel)|set(near)|set(early)|set(middle)|set(modern)):
        target=compact(rel.get(k,missing));stock=compact(base.get(k,missing))
        cells=[]
        for j in range(4):
            proxy=[near,middle,modern,modern][j]
            pred=compact(proxy.get(k,missing))
            grade='提示'
            if f=='config.json' and k=='use_cache':
                pred='true' if j==0 else 'false'
                grade='強' if j==0 else '確證'
            if f=='config.json' and k=='_name_or_path' and j==0:pred='"$path/model_multilang"'
            if f=='config.json' and k in ['dropout','mask_feature_length','mask_feature_prob','mask_time_prob','apply_spec_augment']:
                grade='確證' if k in ['dropout','apply_spec_augment'] else '強'
            if f=='config.json' and k in ['_name_or_path','torch_dtype','dtype']:grade='強'
            if f=='tokenizer.json' and k=='post_processor':grade='強'
            if k=='transformers_version':
                pred=['"4.36.2"','"4.44.0"','"5.15.0"','"5.15.0"'][j]
                grade=['提示','強','確證','確證'][j]
            verdict='一致' if pred==target else '不一致'
            if k in ['is_local','local_files_only'] and j>=2:verdict=grade='無法判定'
            if j==0 and compact(near.get(k,missing))!=compact(early.get(k,missing)) and k!='transformers_version':
                verdict=grade='無法判定'
            cells.extend([pred,verdict,grade])
        keys.append([f,k,lno(b/f,k),lno(p/f,k),stock,target,stock==target,compact(early.get(k,missing)),compact(near.get(k,missing)),compact(middle.get(k,missing)),compact(modern.get(k,missing)),*cells])
dump('keys.tsv','file key B_line P_line B P same 4.35.2 4.37.2 4.44.0 5.15.0 A A_result A_grade B_script B_result B_grade C C_result C_grade D_HEAD D_result D_grade',keys)
def rows(f):
    with (a/'codex-training-extent/results'/f).open() as fp:return list(csv.DictReader(fp,delimiter='\t'))
scales=[]
for t in rows('calibration.tsv')[1:4]:
    factor=2000/float(t['steps'])
    scales.append([t['model'],t['base'],t['steps'],t['peak'],t['B'],t['all'],float(t['all'])*factor,float(t['all'])*math.sqrt(factor)])
dump('scale.tsv','tag base steps lr batch observed if_linear if_sqrt',scales)
adam=rows('adam_bounds.tsv')[-1]; assert adam['t']=='2000'
m=v=u=area=0.
for t in range(1,2001):
    grad=1e-6*math.exp(.00285*(t-1000))
    lr=1e-5*min((t-1)/500,(2001-t)/1500)
    m=.9*m+.1*grad;v=.999*v+.001*grad**2
    u+=lr*(m/(1-.9**t))/(math.sqrt(v/(1-.999**t))+1e-8)
    area+=lr
x=float(adam['x']); y=float(adam['y'])
rounded=struct.unpack('e',struct.pack('e',x-u))[0]
assert rounded==y
dump('adam.tsv','coordinate index x target sum_lr delta x_minus_delta rounded_fp16',[[adam['coordinate'],adam['index'],x,y,area,u,x-u,rounded]])
import wave
audio=[]
for rev in revs:
    for l in git('ls-tree','-rl',rev,'sample_corpus').splitlines():
        if not l.endswith('.wav'):continue
        _,_,blob,size,name=l.split()
        data=sp.check_output(['git','-C',str(r),'cat-file','blob',blob])
        if data:
            with wave.open(io.BytesIO(data)) as wv:
                attrs=[wv.getnframes(),wv.getframerate(),wv.getsampwidth(),wv.getnchannels(),any(wv.readframes(wv.getnframes()))]
        else:attrs=['-']*5
        audio.append([rev,name,blob,size,*attrs])
dump('wav.tsv','rev path git_blob bytes frames Hz sample_bytes channels any_nonzero_PCM_byte',audio)
controls=[]
for d in sorted(h.glob('models--*')):
    for s in sorted((d/'snapshots').glob('*')):
        f=s/'config.json'
        if not f.exists(): continue
        cfg=load(f)
        if cfg.get('model_type')!='whisper':continue
        for k in ['forced_decoder_ids','suppress_tokens','apply_spec_augment','dropout','mask_feature_length','mask_feature_prob','mask_time_prob','use_cache','transformers_version']:
            controls.append([d.name,s.name,k,lno(f,k),compact(cfg.get(k,missing))])
dump('controls.tsv','repo snapshot key config_line value',controls)
matches=[]
for ver in ['4.35.2','4.37.2','4.44.0']:
    for name,source in [('config.json','config.json'),('generation_config.json','model_generation_config.json')]:
        x=load(out/('save_'+ver)/source);y=load(p/name)
        diff=sorted(k for k in x.keys()|y.keys() if x.get(k,missing)!=y.get(k,missing))
        assert x.keys()==y.keys()
        x.update({k:y[k] for k in diff})
        matches.append([ver,source,len(y),len(y)-len(diff),','.join(diff),(json.dumps(x,sort_keys=True,indent=2)+'\n').encode()==(p/name).read_bytes()])
dump('format.tsv','version source keys same changed identical_after_replacement',matches)
