"""Verify artifact paths, tables, visible key results and the chart."""
from common import *
import ast,re,xml.etree.ElementTree as ET
for f in (ROOT/'scripts').glob('*.py'):ast.parse(f.read_text())
doc=(ROOT/'CODEX_TRAINING_EXTENT.md').read_text()
refs=re.findall(r'\]\(([^)]+)\)',doc)
local=[f for f in refs if not f.startswith('https://')]
for f in local:
    assert (ROOT/f).is_file() and (ROOT/f).stat().st_size>0,f
for i,l in enumerate(doc.splitlines()):
    if not l.startswith('|'):cols=0;continue
    n=len(re.findall(r'(?<!\\)\|',l))
    assert not cols or cols==n,(i,l)
    cols=n
assert doc.count('$$')%2==0 and doc.count('$')%2==0
assert ET.parse(OUT/'evidence.svg').getroot().tag.endswith('svg')
q=load('summary')[0];bounds=load('adam_bounds')
assert q['model']=='HF'
for key in [f"{100*float(q['all']):.3f}%",f"{float(q['stable']):.2f}",*(r['first_t'] for r in bounds),f"{int(load('diagnostics')[0]['n_texts']):,}",f"{int(load('control')[0]['nonzero']):,}"]:
    assert key in doc,key
for k,row in enumerate(load('summary')):
    label='**ADI**' if k==0 else row['model']
    match=next(l for l in doc.splitlines() if l.startswith('| '+label+' |'))
    for col in ['all','encoder','decoder','token','LN_weight','LN_bias','bias']:
        expected=f"{float(row[col])*100:.3f}"
        assert expected in match,(label,col,expected)
assert all(r['result']=='PASS' for r in load('validation'))
save('report_check',[dict(local_links=len(local),unique_local=len(set(local)),chart='parsed',component_rows=len(load('summary')),checks=len(load('validation')),status='PASS')])
