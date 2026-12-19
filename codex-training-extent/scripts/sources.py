from common import *
import sys,hashlib,json,zipfile,pickletools,re,importlib.metadata as md,subprocess
save('software',[dict(name=p,version=sys.version.split()[0] if p=='python' else md.version(p)) for p in ['python','numpy','scipy','torch','safetensors','transformers','tokenizers','regex','opencc-python-reimplemented']])
src=[]
for f in sorted(HUB.glob('*/snapshots/*')):
    src.append(dict(repo=f.parents[1].name,revision=f.name,main=(f.parents[1]/'refs/main').read_text().strip()==f.name if (f.parents[1]/'refs/main').exists() else '',files=' '.join(sorted(q.name for q in f.iterdir()))))
save('inventory',src)
git=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
save('sources', [dict(tag=k,repo=(pins[k][0] if k!='code' else 'adi-gov-tw/Taiwan-Tongues-ASR-CE'),rev=(pins[k][1] if k!='code' else git),file=f.name,
     sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for k in [*pins,'code'] for f in sorted((UP if k=='code' else path(k)).iterdir()) if f.name in ['train_asr.py','train.sh','requirements.txt','README.md','trainer_state.json','config.json','training_args.bin','tokenizer.json','vocab.json']])
prior=Path(os.getenv('LINEAGE',ROOT.parent/'codex-lineage/results'))
with open(prior/'weight_hashes.tsv') as fp: hashes=list(csv.DictReader(fp,delimiter='\t'))
for r in hashes:
    f=path(r['tag'])/r['file']
    assert f.stat().st_size==int(r['bytes']) and (not f.is_symlink() or f.readlink().name==r['sha256'])
assert sorted(r['sha256'] for r in hashes if r['tag']=='B26')==sorted(r['sha256'] for r in hashes if r['tag']=='NY')
save('prior_hashes',hashes)
with open(prior/'taiwan_summary.tsv') as fp:
    save('prior_checks',[r for r in csv.DictReader(fp,delimiter='\t') if r['scope']=='all' and (r['left']=='V2' or (r['left'],r['right']) in [('HF','CT'),('B25','SH'),('SH','B25')])])
fields='do_train do_eval per_device_train_batch_size gradient_accumulation_steps learning_rate weight_decay adam_beta1 adam_beta2 adam_epsilon num_train_epochs max_steps lr_scheduler_type warmup_steps bf16 fp16 optim'.split()
with zipfile.ZipFile(path('NY')/'training_args.bin') as z:
    data=z.read('training_args/data.pkl')
ops=[(o.name,v,i) for o,v,i in pickletools.genops(data) if o.name not in ['BINPUT','LONG_BINPUT','GLOBAL','MEMOIZE']]
args=[]
for i,(op,key,pos) in enumerate(ops):
    if key in fields:
        code,val,offset=ops[i+1]
        if code in ['NEWFALSE','NEWTRUE']:val=code=='NEWTRUE'
        assert code in ['NEWFALSE','NEWTRUE','BININT1','BININT2','BININT','BINFLOAT','BINUNICODE']
        args.append(dict(field=key,key_byte=pos,value_byte=offset,opcode=code,value=val))
assert set(r['field'] for r in args)==set(fields)
save('args',args)
pars={x['field']:x['value'] for x in args}
def at(k,lines):
    return '\n'.join((path(k)/'README.md').read_text().splitlines()[i-1] for i in lines)
def card(k,field):
    return re.search('^- '+field+': (.*)$',(path(k)/'README.md').read_text(),re.M)[1]
def rec(k,s='',lr='',batch='',epoch='',h='',warm='',sched='',source='',kind='',lastlr=''):
    return dict(model=k,base='B25' if k=='SH' else 'V2',steps=s,peak=lr,B=batch,epochs=epoch,hours=h,warmup=warm,schedule=sched,peak_steps=s*lr if lr and s else '',last_logged_lr=lastlr,source=source,note=kind)
runs=[]
for k,lines in [('TH','36,59-77'),('TW','39,62-80'),('TS','35,58-72'),('SH','17,39-63')]:
    s=int(card(k,'training_steps')); lr=float(card(k,'learning_rate')); last=''
    src='README.md:'+lines
    if k!='SH':
        j=json.load(open(path(k)/'trainer_state.json'))
        assert j['global_step']==s
        e=j['epoch'];last=[v['learning_rate'] for v in j['log_history'] if 'learning_rate' in v][-1]
        src+=' trainer_state.json:4-5,log_history'
    else:
        e=float(at(k,[63]).split('|')[2])
    runs.append(rec(k,s,lr,int(card(k,'total_train_batch_size' if k=='SH' else 'train_batch_size')),e,'',int(card(k,'lr_scheduler_warmup_steps')),card(k,'lr_scheduler_type'),src,'no weights' if k=='TS' else 'nominal steps',last))
# Paper values manually transcribed from the cited PDF tables, checked against cards.
assert 'Twister' in at('B25',[57]) and '10,000' in at('B26',[50])
save('paper_data',[dict(model=k,url='https://arxiv.org/pdf/'+paper,locator=loc,item=item,value=value) for k,paper,loc,item,value in [
 ('B25','2506.11130','p4 Table I, IV.B','raw hours; Mandarin left after filtering','10000+1738+11; 4000'),
 ('B25','2506.11130','p5 Table II','final Mandarin long/short, English, mixed hours','4000+70+10+1715'),
 ('B25','2506.11130','p5 IV.C','steps, batch, LR, H100 GPUs; shared language initialization','10000,256,2e-5,8; mean(zh,en)'),
 ('B26','2603.19259','p5 §§4.1–4.2','synthetic hours approximate','10000')]])
runs.extend([rec('B25',10000,2e-5,256,'',4000+70+10+1715,'','','README.md:6-7,14,57,91-100; arXiv 2506.11130 Tables I-II, IV.C','paper final corpus; mixed/reused'),
 rec('B26','',pars['learning_rate'],pars['per_device_train_batch_size']*pars['gradient_accumulation_steps'],pars['num_train_epochs'],10000,pars['warmup_steps'],pars['lr_scheduler_type'],'B26 README.md:8-9,27,50,61-63,128; NY README.md:64,76,142; args.tsv; arXiv 2603.19259 §4','approx hours; recipe only, B per device; do_train=False'),
 rec('HF',source='README.md:8,32,48-49; config.json:5,20,22-23,36,46-50',kind='unknown production settings')])
save('recipes',runs)
facts=[]
for k in ('V2','HF'):
    f=path(k)/'config.json'
    config=json.load(open(f))
    for i,s in enumerate(f.read_text().splitlines(),1):
        key=s.strip().split('"')[1] if '"' in s else None
        if key in ['vocab_size','transformers_version','d_model','apply_spec_augment','mask_time_prob','dropout','encoder_layers','decoder_layers','max_target_positions','torch_dtype','_name_or_path']:
            facts.append(dict(tag=k,file='config.json',line=i,value=f'{key}={config[key]}'))
for name,lines in [('train.sh',[32,41,44,46,48,50,51,54,55,60,63,65,68]),('train_asr.py',[127,145,224,253,554,584,685,697,715]),('requirements.txt',[2]),('README.md',[104])]:
    for i in lines:
        s=(UP/name).read_text().splitlines()[i-1].strip()
        facts.append(dict(tag='code',file=name,line=i,value=s if name!='README.md' else '40 GB+ / 200 h / 72 h'))
save('settings',facts)
