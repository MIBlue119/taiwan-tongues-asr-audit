"""Anonymous, read-only HF API survey. Persist derived TSV only. Never downloads weights."""
import csv, json, os, re, socket, sys, time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode, urlsplit, quote
from urllib.error import HTTPError,URLError
from inventory import out
base='https://huggingface.co/api/models'
local_login=os.getenv('USER','').casefold()
terms='taiwan taiwanese taigi hokkien minnan nan-tw nan_tw hakka hak zh-TW zh_tw tw formosan whisper-large-v2 whisper_large_v2 faster-whisper-large-v2 large_v2_nan Breeze-ASR Taiwan-Tongues TAT_TD code-switching codeswitching 台語 台灣 客語'.split()
authors='adi-gov-tw MediaTek-Research formospeech yfliao Speech-AI-Research-Center taiwanmobile TWM JacobLinCool Jobaula cathyi EricChang thomas0104 shaobai880824 WANGTINGTING XA9 ouob Gordon119 NTU NTNU NTUT NYCU AcademiaSinica'.split()
filters='nan hak zh-TW taiwanese taigi hakka base_model:finetune:openai/whisper-large-v2 base_model:quantized:openai/whisper-large-v2'.split()
queries=[{k:t} for k,l in [('search',terms),('author',authors),('filter',filters)] for t in l]
queries+=[{'filter':f,'search':t} for f in ('whisper','faster-whisper','ctranslate2','automatic-speech-recognition') for t in ['tw','zh','nan','hak','taiwan','large-v2']]
queries+=[dict(filter='whisper',sort='downloads',direction=-1,search='large-v2')]
def pages(url):
    while url:
        assert urlsplit(url).netloc=='huggingface.co'
        from urllib.parse import unquote
        visible=unquote(url).casefold()
        if '@' in visible or (local_login and local_login in visible):
            raise URLError('redacted local identifier')
        req=Request(url,headers={'User-Agent':'asr-lineage-research/1.0','Accept':'application/json'})
        for attempt in range(3):
            try:
                with urlopen(req,timeout=25) as r:
                    page=json.load(r); link=r.headers.get('Link','')
                break
            except HTTPError as exc:
                if exc.code not in (429,502,503) or attempt==2:raise
                time.sleep(8*(attempt+1))
        yield page
        nxt=re.search('<([^>]+)>; rel="next"',link)
        url=nxt[1] if nxt else None
def main():
    def table(name,cols):
        w=csv.writer((out/('api_'+name+'.tsv')).open('w',buffering=1),delimiter='\t',lineterminator='\n')
        w.writerow(cols.split());return w
    log=table('query','url status entries')
    for q in queries:log.writerow([base+'?'+urlencode(q),'planned',''])
    try:ips={s[4][0] for s in socket.getaddrinfo('huggingface.co',443)}
    except socket.gaierror as ex:
        log.writerow([base,'dns_failure_'+str(ex.errno),0]);sys.exit('No DNS for huggingface.co')
    if '10.0.0.1' in ips:sys.exit('DNS returned 10.0.0.1')
    hits=table('hits','query repo created modified sha downloads gated tags')
    tree=table('tree','repo rev path bytes oid lfs_sha256')
    history=table('history','repo revision date title')
    shortlist={line.split()[1] for line in (Path(__file__).parent/'pins.tsv').read_text().splitlines()}
    for q in queries:
        url=base+'?'+urlencode(q); count=0
        try:
            for batch in pages(url):
                for m in batch:
                    count+=1
                    rid=m['id']; tags=' '.join(m.get('tags',[]))
                    if m.get('private') or m.get('gated'):
                        log.writerow([rid,'restricted',0]);continue
                    if not re.search('whisper|speech-recognition|asr|ctranslate2',rid+' '+tags,re.I):continue
                    hits.writerow([url,rid,m.get('createdAt'),m.get('lastModified'),m.get('sha'),m.get('downloads'),m.get('gated'),tags])
                    if re.search(r'taiwan|taigi|hokkien|minnan|\bnan\b|nan[-_]tw|\bhak\b|hakka|[-_/]tw\b|formosan|breeze.asr|zh[-_]tw|TAT_TD|code.switch|台灣|台語|客語',rid+' '+tags,re.I) or rid.split('/')[0] in authors or ('sort' in q and count<=50):
                        shortlist.add(rid)
            log.writerow([url,'ok',count])
        except (URLError,TimeoutError) as e:log.writerow([url,getattr(e,'code','transport_error'),count])
    for rid in sorted(shortlist):
        url=base+'/'+quote(rid,safe='/')
        try:
            info=next(pages(url))
            if info.get('private') or info.get('gated'):
                log.writerow([rid,'restricted',0]);continue
            rev=info['sha']
            for batch in pages(url+'/tree/'+rev+'?recursive=true'):
                for x in batch:
                    if x['type']=='file':tree.writerow([rid,rev,x['path'],x['size'],x['oid'],x.get('lfs',{}).get('oid','')])
            for batch in pages(url+'/commits/'+rev):
                for x in batch:history.writerow([rid,x['id'],x['date'],x.get('title','')])
            log.writerow([url,'ok',1])
        except (URLError,TimeoutError) as e:log.writerow([url,getattr(e,'code','transport_error'),0])
if __name__=='__main__':main()
