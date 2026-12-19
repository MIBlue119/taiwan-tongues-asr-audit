"""Rebuild the frozen 120 rows and a separate set of new leads from attributed observations."""
from audit_tables import read,rows,out
from collections import Counter
import json
hf='https://huggingface.co/'
v2='1280/32/32/80/51865'
v3='1280/32/32/128/51866'
turbo='1280/32/4/128/51866'
distil='1280/32/2/80/51865'
shards='model-00001-of-00002.safetensors|model-00002-of-00002.safetensors'
pt='pytorch_model.bin';st='model.safetensors';ct='model.bin'
init=read('candidates_initial.tsv')
assert len(init)==120 and init[12]['repo'].startswith('formospeech/') and init[61]['repo'].endswith('zh-t4')
cache={r['repo']:r for r in read('cache.tsv')}
def more(repo,parent,check,src='',when='未核實'):
    return dict(repo=repo,owner=repo.split('/')[0],affiliation='僅帳號，未核實個人或單位',base_or_lead=parent,upload_or_update=when,check=check,card_or_repo=hf+repo,evidence=src or hf+repo)
phate=hf+'phate334/Breeze-ASR-26-float16-CT2/commit/a6ad5f635ccd2070159cd8d4758623dd78a99969'
added=[
more('jonatasgrosman/whisper-large-zh-cv11','large-v2','卡、CV11 華語、tree'),
more('AImpower/StutteredSpeechASR','large-v2','卡、華語口吃語音、AdaLoRA，另有全量分片'),
more('Scrya/whisper-large-v2-cantonese','large-v2','CV11 粵語、XA9 轉檔卡、tree'),
more('ILRDF/whisper-large-v2-formosan-all-ct2','ILRDF 同名模型','提交有 model.bin，原住民族語',hf+'ILRDF/whisper-large-v2-formosan-all-ct2/commit/9a3a67398e152b1b80e05e7e89dc956eb267c845','提交 2025-06-02'),
more('ivrit-ai/whisper-v2-d4','large-v2','模型樹、希伯來語、英語、tree'),
more('ivrit-ai/faster-whisper-v2-d4','large-v2','模型樹、希伯來語、英語、tree'),
more('hoshiishi/Breeze-ASR-25','large-v2','模型卡與衍生樹，權重分片未核'),
more('phate334/Breeze-ASR-26-float16-CT2','Breeze-ASR-26','轉檔者列出 CT2 float16',phate),
more('phate334/Breeze-ASR-26-int8-CT2','Breeze-ASR-26','轉檔者列出 CT2 int8',phate),
more('ILRDF/whisper-large-v2-formosan-lang-tokens','ILRDF 同名基底','42 個方言詞元，可能與另一帳號同源，不視為獨立權重'),
more('EdoAbati/whisper-large-v2-it','large-v2','CV11 義大利文卡'),
more('BELLE-2/Belle-distilwhisper-large-v2-zh','distil-large-v2','模型卡列 756M，與 1550M 全型有別'),
more('yfliao/whisper-large-v3-turbo','large-v3-turbo','帳號活動及名稱，未當作另一份 large-v2',hf+'yfliao'),
more('shaobai880824/breeze-asr-25-a100-optimized','Breeze-ASR-25 線索','轉換卡所指來源，未證現有檔案',hf+'Jaffe2718/ggml-whisper-unofficial/blob/main/README.md'),
more('elvismtw/whisper_large_v2_pure_canto_mix_mandalish','名稱線索','粵語混用，未確定結構'),
more('jed351/whisper-large-v2-LORA-zh-HK','名稱線索','港式中文 LoRA 線索'),
more('johnnycpu/taiwan-tongues-welfare-asr-lora','ADI HF','卡稱以 ADI 為底的下游 LoRA'),
more('bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.1','large-v2','卡指向 V2，名稱為臺灣華語 LoRA'),
more('bearbearyu1223/whisper-large-peft-lora-zh_TW-v0.2','large-v2','卡指向 V2，名稱為臺灣華語 LoRA'),
more('VocaLink/vocalink-whisper-atypical-zh-tw-v1','WANGTINGTING vol2','卡指明未公布模型權重'),
more('jshrdt/lowhipa-large-cv','large-v2','多語音標辨識，PEFT LoRA，非臺灣專用'),
more('jshrdt/lowhipa-large-comb','large-v2','多語音標辨識，PEFT LoRA，非臺灣專用'),
more('vumichien/whisper-large-v2-mix-jp','large-v2','下載量索引，設定與完整 PyTorch 檔'),
more('byoussef/whisper-large-v2-Ko','large-v2 名稱','下載量索引，6.17 GB 檔案頁，維度待核'),
]
added[12]['affiliation']='廖元甫，HF 自介及中心連結'
# n = row number excluding the header. Tree / blob / commit = observed filename.
files={13:shards,17:shards,18:ct,63:shards,64:shards,65:ct,66:ct,67:'float16/model.bin|int8/model.bin|int8_float16/model.bin',
70:ct,71:ct,72:ct,75:ct,76:ct,78:ct,80:ct,82:ct,85:st+'|'+pt,86:st+'|'+pt,88:ct,91:ct,92:ct,93:st,95:st,96:ct,99:shards,
100:pt,101:shards,102:ct,103:ct,104:ct,105:pt,106:pt,107:pt,108:st+'|'+pt,109:pt,110:shards,112:st,119:ct,120:st,
121:pt,122:shards,123:pt,124:ct,125:shards,126:ct,132:pt}
file_notes={72:'card',99:'first_shard_and_numbering',124:'commit'}
source={67:hf+'shdennlin/breeze-asr-25-ct2/commit/033378445feef4dfd07c173ae8ba12f444ac2aa1',72:hf+'Vonernue/WhisperLiveKit-Breeze-ASR-25/blob/main/README.md',124:added[3]['evidence']}
for x in read('search_blobs.tsv'):
    for n in [18,100,105,106,107]:
        if x['url'].startswith(init[n-1]['card_or_repo']+'/blob/'):source[n]=x['url']
files[143]=pt
files[144]=st
source[143]=hf+'vumichien/whisper-large-v2-mix-jp/tree/2e70acad915645dc9cd824b77c9803af349fe2bc'
source[144]=hf+'byoussef/whisper-large-v2-Ko/blob/main/model.safetensors'
files[128]=ct
source[128]=hf+'phate334/Breeze-ASR-26-float16-CT2/commit/cd241b7f47f4a9c731dc65ca60e3a031d80eb95c'
file_notes[128]='commit'
# Do not silently treat CT2 conventions as verified listings.
for n in (68,69,74,77,79,90,129):
    files[n]=ct
    file_notes[n]='CT2 convention, verify path'
    source[n]=phate if n in (79,129) else (init+added)[n-1]['card_or_repo']
cfg={n:(v2,'config') for n in (63,64,95,99,101)}
cfg.update({108:('1024/24/24/80/51865','medium template'),109:('512/6/6/80/51865','base template'),110:(v3,'v3 template'),111:(turbo,'config'),112:(turbo,'config'),113:(distil,'config'),104:(distil,'distil template'),114:(v3,'config'),117:(turbo,'encoder source only'),118:('1280/32/32/80/51907','parent + 42, inferred'),130:('1280/32/32/80/51907','parent + 42, inferred'),132:(distil,'distil template'),133:(turbo,'name only template')})
src_cfg={99:hf+'ILRDF/whisper-large-v2-formosan-all/commit/8384dadba7c07ee775f942c714b67b2b965de193',108:hf+'openai/whisper-medium/blob/main/config.json',109:hf+'openai/whisper-base/blob/main/config.json',110:hf+'openai/whisper-large-v3/blob/main/config.json',112:hf+'NUTN-KWS/Whisper-Taiwanese-model-v0.5/blob/936afb1b5636c6ef2c8dddd409f971bc21c7a2e8/config.json',117:hf+'openai/whisper-large-v3-turbo/blob/main/config.json',133:hf+'openai/whisper-large-v3-turbo/blob/main/config.json',104:hf+'distil-whisper/distil-large-v2/blob/main/config.json',132:hf+'distil-whisper/distil-large-v2/blob/main/config.json'}
cfg.update({143:(v2,'config'),109:('512/6/6/80/51865','config'),122:(v2,'config'),125:(v2,'config')})
src_cfg[122]=hf+'AImpower/StutteredSpeechASR/commit/61e329655c494a85bfa69d4a33fc9888a6a34618'
src_cfg[109]=hf+'ouob/whisper-hakka-t1/blob/a203a0643130bda36337f86f7f3260506de5373d/config.json'
gates={13:'manual',110:'yes',118:'yes',130:'yes'}
excluded={8:'large-v3',104:'unknown',108:'medium',109:'unknown',110:'large-v3',111:'turbo',112:'turbo',113:'unknown',114:'large-v3',116:'unknown',117:'turbo',132:'unknown',133:'turbo'}
ex_name={104:'蒸餾版，解碼器 2 層',109:'base，非 small',113:'蒸餾版，解碼器 2 層',116:'Embed2ASR，非 Whisper 全型',117:'只用 turbo 編碼器作分類',132:'蒸餾版 756M'}
adapters={21,81,136,137,138,139,140,141,142,*range(23,32),*range(46,62)}
unknown={20,22,*range(32,46),83,84,87,97,98,115,134,135}
confirmed_cards={12,13,16,17,18,20,21,22,32,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,80,81,82,83,84,85,86,88,90,92,93,94,95,96,99,101,102,108,109,111,112,113,114,115,116,117,119,120,121,122,123,125,126,127,131,132}
# Only positive observations of a specific filename may enter the verified queue.
def extend(n,a):
    r=a.copy();repo=r['repo'];url=r['card_or_repo'];c=cache.get(repo)
    gate=gates.get(n,'false' if c or n in files or n in confirmed_cards or n in (26,137,138,139,140,141,142) else 'unknown')
    if n in (79,129):gate='unknown'
    if n in (12,16,73,127,131):
        fsource=url+'/tree/main'
        typ='unresolved, check tree'
    else:fsource=typ=''
    if n in (89,94,62):gate='unknown'
    if n==15:r.update(check='全權重、兩片雜湊、設定、training_args 靜態解析 NY',upload_or_update='中心自報 2026-04-14，HF 建庫 04-16')
    if n==14:r.update(check='全權重、CT2 設定、詞表及雜湊 OU',base_or_lead='large-v2 同形，未證為 FormoSpeech 轉檔')
    if n==19:r.update(check='全權重、CT2 設定、詞表及雜湊 XA。卡中文字為 vol2，連結指初版',base_or_lead='WANGTINGTING 系列，原檔未比')
    if n==26:r.update(check='可見 tree 僅 .gitattributes，9481173',evidence=url+'/tree/main')
    if n==79:r.update(evidence=phate,check='轉檔者列出 int8_float16')
    if n==82:r.update(check='模型卡稱 LoRA 合併後轉 CT2，另核 model.bin')
    if n==84:r.update(check='同帳號模型卡提 model.bin，架構與實檔待核')
    if n==99:r.update(check='設定、第一片 SHA-256，原住民族語',upload_or_update='設定提交 2025-05-09')
    if n in [119,120]:r.update(check='ADI 後續版，另列下載核對，不列 v1 先行來源')
    dims,ev=cfg.get(n,('////','model card / family' if n in confirmed_cards or n in gates else 'name / index'))
    dimsrc=src_cfg.get(n,url+'/blob/main/config.json' if ev=='config' else r['evidence'] if ev=='name / index' else url)
    name=files.get(n,'');fsource=source.get(n,url+'/tree/main') if name else fsource
    typ=file_notes.get(n,'tree / blob' if name else typ)
    if c:
        dims='/'.join(c[k] for k in ('d_model','encoder','decoder','n_mels','vocab'))
        dimsrc=url+'/tree/'+c['revision'];ev='weight headers'
        name='|'.join(x['file'] for x in read('inventory.tsv') if x['repo']==repo and x['file'].endswith(('.safetensors','.bin')) and x['file']!='training_args.bin')
        typ='local';fsource=dimsrc
    shape=excluded.get(n,'LoRA' if n in adapters else 'unknown' if n in unknown else 'large-v2')
    if c and c['compared']=='full':
        cat='full';why=''
    elif n in excluded:cat='excluded';why='結構排除，'+ex_name.get(n,shape)+'，'+dims
    elif n in gates:cat='gated';why='限制存取，未下載'
    elif n in (26,140):cat='empty';why='所見版本無權重'
    elif n==115:cat='withdrawn';why='卡載暫時下架'
    elif n in adapters:cat='adapter';why='調適器或名稱線索，未重建合併權重'
    elif n in unknown:cat='unknown';why='結構待查，未確認有完整同形檔'
    elif name and gate=='false':cat='queue';why='快取無檔，見 to_download'
    else:cat='unresolved';why='快取無檔，完整檔名或存取狀態待查'
    if n in (12,16,73,127,131):why='快取無檔，to_download 列庫名，尚缺確切檔名'
    if n==20:why='PEFT 與 adapter_config 警示，未確認調適方法或全量檔'
    if n==21:why='轉檔提交的主檔雜湊同 V2，未比調適器'
    if n==115:ev='model card, distillation'
    if n==116:ev='model card, different architecture'
    if n==6:r['check']+='，同形舊版，非 v2 微調'
    if n==144:dimsrc=source[144]
    if n==26:dimsrc=url+'/tree/main'
    if n in (137,138,139,140,141,142):ev='model card';dimsrc=url
    if n==81:name='adapter_model.safetensors';typ='card';fsource=url
    if n in [83,84]:name=ct;typ='card only';fsource=url
    if n in (68,69,74,77,90):r['check']='模型卡載 CT2，依格式預期 model.bin，未核路徑'
    if n==89:r['check']='模型名稱與索引，未確認檔案'
    if n==13:r.update(check='公開卡、可見目錄，人工核准，未取權重')
    if n==118:r['check']='卡列 42 個方言詞元，存取受限'
    if n in (12,16,62,73,127,131):r['check']+='，未核單檔或分片'
    if n in [108,109,110,111,112,113,114,116,117]:r['check']='不同結構，見 shape_evidence 及 dim_source'
    if n in (63,64,95,99,101):r['check']+='，核設定維度'
    return dict(**r,row=n,shape_class=shape,gated=gate,in_cache='yes' if c else 'no',compared='full' if cat=='full' else 'no',reason_not_compared=why,status=cat,shape_evidence=ev,**dict(zip(('d_model','encoder_layers','decoder_layers','n_mels','vocab'),dims.split('/'))),dim_source=dimsrc,weight_filenames=name,file_evidence=typ,file_source=fsource)
def run():
    data=[extend(n,x) for n,x in enumerate(init+added,1)]
    assert len({a['repo'] for a in data})==len(data)
    rows('candidates.tsv',data[:120]);rows('supplement.tsv',data[120:])
    rows('gated.tsv',(x for x in data if x['gated'] in ('manual','yes','auto')))
    rows('unresolved.tsv',(x for x in data if x['status'] in ('unknown','adapter','unresolved','empty','withdrawn')))
    rows('unchecked_large_v2.tsv',(x for x in data if x['shape_class']=='large-v2' and x['compared']=='no'))
    rows('to_download.tsv',({k:x[k] for k in ('repo','weight_filenames','file_evidence','file_source','gated','in_cache','shape_class','shape_evidence','dim_source','row','base_or_lead')} for x in data if x['shape_class']=='large-v2' and x['compared']=='no' and x['gated']=='false'))
    def counts(l):
        return dict(n=len(l),**{k:dict(Counter(x[k] for x in l)) for k in ['status','shape_class','gated','compared']},untested_v2=sum(x['shape_class']=='large-v2' and x['compared']=='no' for x in l))
    stats={key:counts(items) for key,items in [('initial',data[:120]),('supplement',data[120:]),('combined',data)]}
    (out/'scope.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    print(stats['combined'])
if __name__=='__main__':run()
