"""Optional fresh anonymous metadata verification, no weights or repository code."""
import csv, socket, json, sys, os, re
from pathlib import Path
from urllib.parse import quote
from urllib.error import URLError
from hub_api import base, pages
from inventory import out
path=Path(__file__).resolve().parents[1]/'results'
def refs():
    for f in ('candidates.tsv','supplement.tsv'):
        if (path/f).exists():
            yield from csv.DictReader((path/f).open(),delimiter='\t')
def verify():
    try:
        if any(x[4][0]=='10.0.0.1' for x in socket.getaddrinfo('huggingface.co',443)):
            yield ['*','dns_10.0.0.1'];return
    except socket.gaierror as ex:
        yield ['*','dns_failure_'+str(ex.errno)];return
    for x in refs():
        rid=x['repo']
        if x.get('gated') in ('manual','auto','yes'):
            yield [rid,'known_gate_skipped'];continue
        url=base+'/'+quote(rid,safe='/')
        try:
            m=next(pages(url))
            if m.get('private') or m.get('gated'):
                yield [rid,'restricted',m.get('gated')];continue
            rev=m['sha']
            weights=[]
            for tree in pages(url+'/tree/'+rev+'?recursive=true'):
                for item in tree:
                    name=item['path']
                    if item['type']!='file' or not re.search(r'(^|/)(?:adapter_model|pytorch_model|model)(?:-\d+-of-\d+)?\.(bin|safetensors)$',name):continue
                    weights.append([name,item['size'],item.get('lfs',{}).get('oid','')])
            for weight in weights or [['','','']]:
                yield [rid,'found' if weights else 'no_standard_weight',m.get('gated'),rev,m.get('downloads'),*weight]
        except (URLError,TimeoutError,ValueError,KeyError) as e:yield [rid,str(getattr(e,'code','transport_or_metadata_error'))]
if __name__=='__main__':
    with (out/'refresh.tsv').open('w') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow('repo status gated revision downloads file bytes sha256'.split())
        for row in verify():writer.writerow(row+['']*(8-len(row)))
