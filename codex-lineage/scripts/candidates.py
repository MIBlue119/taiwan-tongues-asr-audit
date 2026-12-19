"""Join manually reviewed card/commit evidence to the date and digest tables."""
from inventory import *
from collections import Counter
def read(name):
    return list(csv.DictReader((out/name).open(),delimiter='\t'))
listing={}
for f in ('listings.tsv','listings_search.tsv'):
    for r in read(f):
        if re.search('20[0-9]{2}$',r['displayed_update']):listing[r['id']]=r
base='https://huggingface.co/'
candidates={}
def add(repo,parent,check,when='',src='',person=''):
    owner=repo.split('/')[0]
    if not person:person=links.get(owner,'僅帳號，未核實個人或單位')
    if not when and repo in listing:
        when='更新 '+listing[repo]['displayed_update']
        if not src:src=listing[repo]['source']
    candidates[repo]=dict(repo=repo,owner=owner,affiliation=person,base_or_lead=parent,upload_or_update=when or '未核實',check=check,card_or_repo=base+repo,evidence=src or base+repo)
links={'adi-gov-tw':'數產署，官方 GitHub 列台灣大哥大執行維護','thomas0104':'HF 自介及長庚論文，Yueh-Che Hsieh，見報告','MediaTek-Research':'聯發科研究團隊，論文作者見報告','Speech-AI-Research-Center':'陽明交大，yfliao 個人頁、中心公告','formospeech':'組織自介，臺師大李鴻欣創辦、陳力瑋支援','JacobLinCool':'同名 GitHub、HF 自介，林振可，臺師大背景','openai':'OpenAI 官方模型庫','Systran':'SYSTRAN 組織模型卡','NUTN-KWS':'臺南大學，模型卡自述'}
d25=base+'models?other=base_model%3Afinetune%3AMediaTek-Research%2FBreeze-ASR-25'
for tag,r,p in snapshots():
    if tag in {"SM","NY","XA","OU"}:continue
    parent={'V1':'large 初版','V2':'large-v2 基準','V3':'large-v3','SH':'Breeze-ASR-25'}.get(tag,'large-v2')
    when={'V2':'2022-12-05 原模型，2023-08-23 safetensors','SY':'2023-03-23 上傳，03-30 修訂','B25':'2025-06-06 模型提交','B26':'2025-11-28 模型提交','CT':'2025-10-01 上傳','HF':'2025-10-01 上傳','SH':'更新 2025-08-03','TH':'2023-05-25 權重異動'}.get(tag,'')
    src={'CT':base+r+'/commits/d7f1af144a6ff842e8ace2333077e2a5aac98380','TH':base+r+'/commit/9a1e0528318d9f7435b54536ea88f42ed647793e','SH':d25}.get(tag,base+r+'/commits/main' if when else '')
    test='檔案、卡、設定、全權重 '+tag if tag!='V3' and list(out.glob(tag+'_*.sha256')) else '卡、設定與結構，未比權重'
    add(r,parent,test,when,src)
add('thomas0104/large_v2_nan_tw_so_short_30s','large-v2','卡，台語連續劇')
add('formospeech/whisper-large-v2-taiwanese-hakka-v1','large-v2','卡，需同意條件，未存取檔案')
add('ouob/whisper-large-v2-taiwanese-hakka-v1-ct2','名稱似客語版 CT2，未證母檔','索引',src=base+'ouob/models')
add('Speech-AI-Research-Center/Breeze-ASR-26','large-v2，與聯發科同名','卡及 yfliao 動態，未證逐值相同','中心公告 2026-04-14','https://sites.google.com/nycu.edu.tw/sarc/news')
for suffix in ('','-vol2'):add('WANGTINGTING/whisper-large-v2-zh-TW'+suffix,'large-v2','卡，Common Voice 16.1')
add('XA9/faster-whisper-large-v2-zh-TW-int8','WANGTINGTING 的 vol2','卡及 model.bin SHA-256')
add('XA9/faster-whisper-large-v2-zh-TW','名稱為 large-v2','索引，母檔待核')
add('JacobLinCool/whisper-large-v2-common_voice_19_0-zh-TW-full-1','large-v2','卡，CV19，PEFT 提示，未證為全量')
add('EricChang/openai-whisper-large-v2-Lora','large-v2','卡，台語 LoRA，另核轉檔機器人提交，未核 adapter')
add('EricChang/Taiwanese-Whisper','未核實','卡稱台語，尺寸待核')
for r in sorted(listing):
    if re.match(r'^(cathyi|EricChang|Gordon119)/.+(?:whisper-large-v2)',r) and r not in candidates:
        add(r,'名稱含 large-v2','只核索引，TAT、TD 或 tw 等字樣，未確認語料或權重形態')
for n,d in [('zh-t4','07-19'),('final-chinese','07-22'),('final-corrected','07-22')]:
    add('shaobai880824/breeze-asr-25-'+n,'Breeze-ASR-25','HF 衍生索引'+('、卡' if n!='zh-t4' else '')+('、第一分片雜湊' if n=='final-corrected' else ''),'更新 2025-'+d,d25)
add('SoybeanMilk/faster-whisper-Breeze-ASR-25','Breeze-ASR-25','卡、提交','2025-06-19 上傳，06-20 更新',base+'SoybeanMilk/faster-whisper-Breeze-ASR-25/commits/dd0b240ce7eb837b6d91dc71aff5b66f8a49071e')
add('phate334/Breeze-ASR-25-ct2','Breeze-ASR-25','衍生索引、tree','更新 2025-06-21',d25)
for r in 'shdennlin/breeze-asr-25-ct2 phate334/Breeze-ASR-25-int8-CT2 thuniverse-ai/Breeze-ASR-25-ct2 WizardForest/faster-whisper-Breeze-ASR-25-int8 jfiekdjdk/Breeze-ASR-25-ct2-int8 Vonernue/WhisperLiveKit-Breeze-ASR-25 168express/Breeze-ASR-25 c1ayvveng/Breeze-ASR-25-faster-whisper'.split():
    add(r,'Breeze-ASR-25 系列線索','名稱或卡，未證同權重'+('，另核雜湊' if r.startswith('WizardForest') else ''),src=d25 if r.startswith(('c1ay','Vonernue')) else '')
for r in 'SoybeanMilk/faster-whisper-Breeze-ASR-26 paulpengtw/faster-whisper-Breeze-ASR-26 weemed/Breeze-ASR-26-ct2 dseditor/Breeze-ASR-26-ct2 phate334/Breeze-ASR-26-int8_float16-CT2 WizardForest/faster-whisper-Breeze-ASR-26-int8 Ryanjelly/gua-hang-taigi-asr shooding/taiwan-breeze-asr-26'.split():
    add(r,'Breeze-ASR-26 系列線索','卡，LoRA' if r.startswith(('shooding','Ryanjelly')) else '名稱、卡或檔案索引'+('，另核雜湊' if r.startswith(('WizardForest','SoybeanMilk','paulpengtw','dseditor')) else ''))
add('rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained','同帳號同名 PyTorch 版','卡，無法反向歸因','自述轉檔 2026-08-22')
add('rhap-llm-audio/Taiwan-Tongues-ASR-CE-pretrained','未核實','僅見轉檔卡指名',src=base+'rhap-llm-audio/faster-Taiwan-Tongues-ASR-CE-pretrained')
add('BELLE-2/Belle-whisper-large-v2-zh','large-v2','卡，中文全量微調','README 可追至 2023-12-19',base+'BELLE-2/Belle-whisper-large-v2-zh/commits/b6e71166a361b2c26b67bda2ff2e432cc2607ce9/README.md')
add('simonl0909/whisper-large-v2-cantonese','large-v2','卡，Common Voice 11 yue')
for r in sorted(listing):
    if re.search('whisper-large-v2-(translate-zh|accented-zh|dharmazen)|Belle-whisper-large-v2-zh|whisper-large-v2-cantonese-[12]',r,re.I) and r not in candidates:add(r,'名稱含 large-v2','索引，中文、翻譯或粵語周邊，未核訓練來源')
for r in read('search_blobs.tsv'):
    repo='/'.join(r['url'].split('/')[3:5])
    if 'large-v2' in repo.lower() and repo not in candidates:add(repo,'名稱含 large-v2','跨語言補查，僅檔案指標',src=r['url'])
for r,parent in [('Jobaula/whisper-medium-nan-tw-common-voice','medium'),('ouob/whisper-hakka-t1','base'),('formospeech/whisper-large-v3-taiwanese-hakka','large-v3'),('NUTN-KWS/Whisper-Taiwanese-Hakka-model-v0.2.6','large-v3-turbo'),('NUTN-KWS/Whisper-Taiwanese-model-v0.5','large-v3-turbo'),('distil-whisper/distil-large-v2','large-v2 蒸餾，非同形'),('NbAiLab/nb-whisper-large','large-v3'),('andybi7676/cool-whisper-hf','蒸餾，權重下架'),('tc3oliver/TingMix-Large','Embed2ASR'),('xamjiang/GongShaHui','large-v3-turbo 語種分類'),('ILRDF/whisper-large-v2-formosan-all','large-v2，原住民族語'),('formospeech/whisper-large-v2-formosan-lang-tokens','ILRDF 版，原住民族語'),('adi-gov-tw/Taiwan-Tongues-ASR-CE-v2.0','large-v2 後續版'),('adi-gov-tw/Taiwan-Tongues-ASR-CE-pretrained-v2.0','後續版')]:
    add(r,parent,'周邊排查，未納入同形候選權重排名')
rows('candidates_initial.tsv',candidates.values())
print(len(candidates),Counter(x['owner'] for x in candidates.values()).most_common(10))
