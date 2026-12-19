"""Rebuild joined comparison and coverage tables inside the Traditional Chinese report."""
from audit_tables import read,out
from pathlib import Path
import os
def cosine(x):return f'{float(x):.5f}' if x else '—'
def pc(x):return f'{float(x)*100:.6f}%'
def distances():
    data={x['tag']:x for x in read('adi_summary.tsv')}
    yield '| 代號 | 到 ADI，分母 ADI | 到 ADI，分母 V2 | 候選到 V2，分母 V2 | 差分餘弦 | 編碼器 | 解碼器 | 嵌入 | 最小單層距離 |'
    yield '|---|---:|---:|---:|---:|---:|---:|---:|---:|'
    for t in 'CT XA V2 SY TH B25 TW SH B26 NY OU V1'.split():
        r=data[t]
        yield '| '+' | '.join([t]+[pc(r[k]) for k in ('rel_adi','rel_v2_denominator','candidate_vs_v2')]+[cosine(r[k]) for k in ('cos','encoder_cos','decoder_cos','embeddings_cos')]+[pc(r['layer_min_rel'])])+' |'
def coverage():
    data=read('candidates.tsv')+read('supplement.tsv')
    codes={'full':'全量','excluded':'結構排除','unresolved':'檔名或存取待查','gated':'存取受限','queue':'待下載','unknown':'結構待查','adapter':'調適器線索','empty':'未見權重','withdrawn':'下架'}
    for i,r in enumerate(data):
        if i in (0,120):
            yield '### '+('原清單 120 筆' if not i else '新增線索 24 筆')
            yield ''
            yield '| 編號 | 儲存庫及模型卡 | 形狀分類 | 維度及證據 | 存取 | 快取 | 查核結果 |'
            yield '|---:|---|---|---|---|---|---|'
        dims='/'.join(r[k] for k in ('d_model','encoder_layers','decoder_layers','n_mels','vocab'))
        if dims=='////':dims='待核'
        if r['shape_evidence']=='weight headers':dims+=' 實測'
        elif r['shape_evidence']=='config':dims+=' 設定'
        elif dims!='待核':dims+=' 推定'
        gate={'false':'公開線索','yes':'受限','manual':'人工核准','unknown':'待查'}[r['gated']]
        state=codes[r['status']]
        if r['status']=='queue' and r['file_evidence'].startswith('CT2'):state+='，路徑推定'
        if r['status']=='queue' and r['row']=='99':state+='，僅核首片'
        if r['row']=='6':state+='，初版對照'
        if r['row'] in ('119','120','137'):state+='，後續版'
        if r['row'] in ('104','113','132'):state+='，蒸餾'
        if r['row']=='109':state+='，base'
        yield f"| {i+1} | [{r['repo']}]({r['card_or_repo']}) | {r['shape_class']} | [{dims}]({r['dim_source']}) | {gate} | {'有' if r['in_cache']=='yes' else '無'} | {state} |"
        if i==119:yield ''
def refresh(s):
    for tag,func in [('distances',distances),('coverage',coverage)]:
        start='<!-- '+tag+' -->';end='<!-- /'+tag+' -->'
        assert s.count(start)==s.count(end)==1
        s=s.split(start)[0]+start+'\n\n'+'\n'.join(func())+'\n\n'+end+s.split(end)[1]
    return s
if __name__=='__main__':
    p=Path(os.environ.get('REPORT',Path(__file__).resolve().parents[1]/'CODEX_LINEAGE.md'))
    p.write_text(refresh(p.read_text()))
