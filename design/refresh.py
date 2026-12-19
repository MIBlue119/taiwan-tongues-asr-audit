"""Rebuild numeric snapshots without writing to research/, eval/ or site/."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FORENSICS = REPO / 'forensics/results'
LINEAGE = REPO / 'codex-lineage/results'
EVAL = REPO / 'eval'
COMPONENTS = ROOT / 'components'


def write(name, data):
    path = COMPONENTS / name / 'data.json'
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t' if path.suffix == '.tsv' else ','))


def lineage():
    pairs = read(FORENSICS / 'summary_pairs.csv')
    layers = read(LINEAGE / 'joint_layers.tsv')
    repos = {r['tag']: r['repo'] for r in read(LINEAGE / 'adi_summary.tsv')}
    labels = {'B25': 'Breeze-ASR-25', 'B26': 'Breeze-ASR-26', 'TH': 'thomas0104・純漢字',
              'TW': 'thomas0104・台語', 'OU': 'ouob・客語轉檔', 'XA': 'XA9・台灣華語',
              'SH': 'shaobai・台語版'}
    def stats(a,b):
        values = [float(r['cos']) for r in layers if {r['left'],r['right']} == {a,b}]
        assert len(values) == 64 and all(map(math.isfinite, values))
        return dict(low=min(values),median=statistics.median(values),high=max(values))
    controls = []
    for a,b,kind in [('B25','TH','independent'),('B26','TW','independent'),('B25','SH','child')]:
        controls.append(dict(left=a,right=b,kind=kind,**stats(a,b)))
    models = []
    for tag, label in labels.items():
        r = next((x for x in pairs if x['block']=='decoder' and x['file'].startswith('pair__adi-pretrained__')
                  and x['b']==repos[tag]),None)
        models.append(dict(tag=tag,label=label,repo=repos[tag],**stats('HF',tag),
                           decoder=float(r['cos_delta_pooled']) if r else None))
    screen = read(FORENSICS / 'screen_fingerprint.csv')
    ok = [r for r in screen if r['status']=='ok']
    subset = [r for r in ok if float(r['d_ct'])>0 and 0<float(r['d_c0'])<.3]
    vals = [float(r['cos_dec2d']) for r in subset if r['cos_dec2d'] and math.isfinite(float(r['cos_dec2d']))]
    cal = read(FORENSICS / 'screen_posctrl_target-breeze-asr-25.csv')
    children = [float(r['cos_dec2d']) for r in cal if r['status']=='ok' and r['repo'].startswith('shaobai880824/')]
    assert len(subset)==260 and len(vals)==251 and len(children)==4
    delta = next(r for r in read(FORENSICS/'summary_delta_vs_base.csv') if r['block']=='ALL'
                 and r['file']=='delta__adi-pretrained__vs__openai-large-v2.summary.json')
    write('lineage',dict(base=delta['base'],delta=float(delta['pooled_rel_delta']),layers=64,
        models=sorted(models,key=lambda r:-r['median']),alias=repos['NY'],controls=controls,
        screen=dict(found=len(screen),ok=len(ok),selected=len(subset),valid=len(vals),
                    low=min(vals),median=statistics.median(vals),high=max(vals),
                    childLow=min(children),childHigh=max(children),childN=len(children))))


def provenance(upstream):
    src=(REPO/'research/scripts/similarity_results.txt').read_text().split('## 基準線')[0]
    commit='c4b2c275ab46b2ba85cac9c3a54c1d11849ca4b0'
    def git(*args):
        return subprocess.check_output(['git','-C',str(upstream),*args]).decode()
    paths=git('ls-tree','-r','--name-only',commit).splitlines()
    prefix='api/stt_streaming/src/'
    scores={}
    for line in src.splitlines():
        if line.startswith('# '):
            path=line[2:]
            if (not path.startswith('api/') and '/' in path) or path in ('audio_utils.py','client.py','main.py'):
                path=prefix+path
        if line.startswith('hf/seq2seq_v4.31.0.py\tratio=') and 'train_asr.py' not in scores:
            path='train_asr.py'
        elif not line.startswith('blob '):
            continue
        scores[path]=(float(re.search(r'\tratio=([.\d]+)',line)[1]),int(re.search(r'tgt_lines=(\d+)',line)[1]))
    files=[]
    for path in paths:
        if not path.endswith('.py'):
            continue
        n=sum(bool(l.strip()) for l in git('show',commit+':'+path).splitlines())
        if not n:
            continue
        ratio, recorded=scores.get(path,(None,n))
        assert n==recorded and (ratio is not None or path=='api/config.py')
        group='other'
        if path=='train_asr.py':
            group='hf'
        elif path.startswith(prefix) and not path.endswith('simple_vad.py'):
            group='voice'
        files.append(dict(path=path,group=group,lines=n,ratio=ratio))
    assert len(files)==26 and len(scores)==25 and sum(f['lines'] for f in files)==5322
    token=src.splitlines()[1]
    write('provenance',dict(commit=commit,tokenRatio=float(re.search(r'token_ratio=([.\d]+)',token)[1]),
        upstreamRetention=float(re.search(r'up_tokens_matched=([.\d]+)',token)[1]),files=files,
        notices={'hf':'保留 Apache-2.0 標頭，未見修改聲明。','voice':'專案內未找到上游的 MIT 授權文字或著作權人姓名。',
                 'other':'未找到可歸屬的上游檔案，無從比對聲明。'}))


def spending():
    rows=read(REPO/'site/data/speech_contracts.csv')
    names={'客委會':'客委會','教育部':'教育部及國教院','原語會':'原民會／原語會','文化部':'文化部'}
    groups=[]
    for key,name in names.items():
        subset=[r for r in rows if r['機關組別']==key]
        groups.append(dict(name=name,count=len(subset),ntd=sum(int(r['金額新臺幣元']) for r in subset)))
    assert len(rows)==sum(g['count'] for g in groups)==24
    assert sum(g['ntd'] for g in groups)==287695504
    ai=[r for r in rows if r['類別']=='族語 AI']
    years=[int(r['立約或決標年']) for r in rows]
    write('spending',dict(years=[min(years),max(years)],groups=groups,aiCount=len(ai),
                          aiNTD=sum(int(r['金額新臺幣元']) for r in ai),
                          reference=dict(name='數產署 ASR 服務分包',ntd=30000000,letter='產服字第 1150020664 號')))


def benchmark(results, raw):
    counts=json.loads((results/'leakage.json').read_text())
    summary_path=results/'summary.json'
    if not raw and not summary_path.is_file():
        raise SystemExit('尚無 summary.json。可用 eval 環境加 --from-hyp 計算完整格。')
    sys.path.insert(0,str(EVAL))
    import common as C
    if raw:
        import score
        boot,seed=score.N_BOOT,C.SEED
    else:
        summary=json.loads(summary_path.read_text())
        res=summary['results'].get('test/common',{})
        boot,seed=summary['n_boot'],summary['seed']
    panels=[]
    for lang in C.LANGS:
        n=counts[lang]['n_test']
        metric='wer' if lang in C.WER_LANGS else 'common'
        cells=[]
        if raw:
            manifest=C.manifest_path(lang,'test')
            refs={r['id']:r['ref'] for r in score.read_jsonl(manifest)} if manifest.exists() else None
            if refs is not None:
                assert len(refs)==n
        for key in C.MODEL_KEYS:
            row={'model':key,'label':C.MODELS[key]['label'].split('/')[-1]}
            record=None
            if raw:
                path=results/'hyp/common/test'/f'{key}.{lang}.jsonl'
                if not path.exists():
                    path=path.with_suffix('.jsonl.gz')
                if path.exists():
                    try:
                        hyps=score.read_jsonl(path)
                    except json.JSONDecodeError:
                        hyps=[]
                    if len(hyps)==n:
                        if refs is not None:
                            assert {h['id']:h['ref'] for h in hyps}==refs
                        norm=score.T.english_words if metric=='wer' else score.T.normalize_common
                        record=score.score_pairs([(norm(h['ref']),norm(h['hyp'])) for h in hyps])
            else:
                item=res.get(key,{}).get(lang,{})
                if item.get('n_files')==n:
                    record=item.get(metric)
            if record:
                row.update(rate=record['cer'],ci95=record['ci95'],n=record['n_utt'])
            else:
                row.update(rate=None,ci95=None,n=None,placeholder=True)
            cells.append(row)
        panels.append(dict(lang=lang,label=C.DATASETS[lang]['label'],origin=C.DATASETS[lang]['origin'],
                           metric='WER' if metric=='wer' else 'CER',expected=n,cells=cells))
    write('benchmark',dict(source='hyp/common/test' if raw else 'summary.json',seed=seed,nBoot=boot,panels=panels))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('chart',choices=['provenance','benchmark','lineage','spending'])
    p.add_argument('--upstream',type=Path)
    p.add_argument('--results',type=Path,default=EVAL/'results')
    p.add_argument('--from-hyp',action='store_true')
    args=p.parse_args()
    if args.chart=='provenance':
        if not args.upstream:
            p.error('請以 --upstream 指向原始專案的 Git 目錄。')
        provenance(args.upstream)
    elif args.chart=='benchmark':
        benchmark(args.results,args.from_hyp)
    elif args.chart=='lineage':
        lineage()
    else:
        spending()
