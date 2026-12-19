"""Read-only cross-checks of the archived measurements and their references."""
from pathlib import Path
import ast, csv, hashlib, json, math, re
from collections import Counter
o=Path(__file__).resolve().parents[1];r=o/'results'
def read(name):
    with (r/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
for f in (o/'scripts').glob('*.py'): ast.parse(f.read_text())
for f in r.glob('*.tsv'):
    with f.open() as s:
        rows=[row for row in csv.reader(s,delimiter='\t') if not row[0].startswith('#')]
        assert len(set(map(len,rows)))==1, f
doc=(o/'CODEX_SCRIPT_VS_MODEL.md').read_text()
for link in re.findall(r'\]\(([^)]+)\)',doc):
    if not link.startswith('https://'):assert (o/link).exists(),link
width=0
for i,line in enumerate(doc.splitlines(),1):
    if line.startswith('|'):
        if width:assert width==line.count('|'),(i,line)
        width=line.count('|')
    else:width=0
for fn,span in re.findall(r'([a-zA-Z0-9_.-]+\.(?:tsv|txt|log|patch|py|json|md)):([0-9,–]+)',doc):
    f=next((d/fn for d in (r,o/'scripts') if (d/fn).is_file()),None)
    if f:
        assert max(map(int,re.findall('[0-9]+',span)))<=len(f.read_bytes().split(b'\n'))-1,(f,span)
hist=read('history.tsv')
assert len(hist)==47 and len({a['first_tree'] for a in hist})==5
assert hist[-1]['first_tree']=='0429c1e'
trees=read('trees.tsv')
for t in 'PC':
    group=[x for x in trees if x['tag']==t]
    assert len(group)==10 and not group[0]['weight_LFS']
    assert len({x['weight_LFS'] for x in group[1:]})==1
    assert all(not re.search('trainer_state|training_args|checkpoint-|results.json|optimizer.pt',x['files']) for x in group)
    assert all(x['taipei'][:10]=='2025-10-01' for x in group[:2])
keys=read('keys.tsv')
assert len(keys)==113
diff=Counter(x['file'] for x in keys if x['same']=='False')
assert diff=={'config.json':15,'generation_config.json':1,'preprocessor_config.json':1}
assert all(x['C_result']==x['D_result'] for x in keys)
assert all(x['equal']=='True' for x in read('ct.tsv'))
assert all(x['identical_after_replacement']=='True' for x in read('format.tsv'))
a=read('weight_groups.tsv')[0]
assert float(a['n'])==1543304960 and float(a['changed'])==1534233294
assert math.isclose(math.sqrt(float(a['delta_sq'])/float(a['base_sq'])),.029821384391817224)
groups=read('weight_scan.tsv')
assert len(groups)==1259 and [x['key'] for x in groups if not float(x['changed'])]==['model.encoder.embed_positions.weight']
assert max(int(x['label_upper_bound']) for x in read('corpus.tsv'))==40
assert all(x['bytes']=='0' for x in read('wav.tsv')[:6])
assert len((r/'decode.tsv').read_text().splitlines())==12
assert json.loads((r/'mini_trainer_state.json').read_text())['global_step']==2
assert (r/'mini.log').read_text().count('PREFIX LazyRow en None [50258, 50260, 50359, 50363]')==5
assert read('adam.tsv')[0]['target']==read('adam.tsv')[0]['rounded_fp16']
print('OK. 47 commits, 20 Hub trees, 113 key rows, 1,259 tensor pairs, 10 decodes and 2 Trainer steps.')
