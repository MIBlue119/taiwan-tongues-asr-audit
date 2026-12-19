from pathlib import Path
import json,csv,hashlib
o=Path(__file__).resolve().parents[1]
hub=Path('$AUDIT_WORK/hf/hub')
p=hub/'models--adi-gov-tw--Taiwan-Tongues-ASR-CE-pretrained-v1.0/snapshots/44a55e62fef44a5508ad146ca6120e850a98ecaf'
paths=[o/'mini/small',o/'mini/out',p]
def cell(x):
    s=json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return s if len(s)<230 else f'{len(x)} sha256='+hashlib.sha256(s.encode()).hexdigest()
with (o/'results/mini_diff.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow(['file','key','small','trained_small','release','trained_matches_release'])
    for name in ('config.json','generation_config.json','preprocessor_config.json','tokenizer_config.json','tokenizer.json'):
        objs=[json.loads((path/name).read_text()) for path in paths]
        for k in sorted(set.union(*(set(i) for i in objs))):
            vals=[cell(x[k]) if k in x else '∅' for x in objs]
            w.writerow([name,k,*vals,vals[1]==vals[2]])
            if k=='post_processor':
                for a,b in zip(['small','experiment','release'],objs):
                    w.writerow([name,'single.'+a,*[' '.join(next(iter(i.values()))['id'] for i in b[k]['single']) if i==a else '—' for i in ['small','experiment','release']],'—'])
