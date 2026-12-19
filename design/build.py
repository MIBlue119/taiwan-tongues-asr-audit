"""Render standalone, script-free figures from their checked-in data.json."""
from html import escape
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPONENTS = ROOT / 'components'
CSS = (ROOT/'audit.css').read_text()
DEMO = """html{color-scheme:light dark}body{margin:0;background:#fafaf7;color:#1d1d1b;font:16px/1.7 "Noto Sans TC","PingFang TC","Noto Sans CJK TC",system-ui,sans-serif}
@media(prefers-color-scheme:dark){body{background:#141412;color:#ecebe6}}
main{max-width:880px;margin:auto;padding:0 clamp(16px,4vw,32px)}
@media print{body{background:white}main{padding:0}}"""


def e(x):
    return escape(str(x))


def fmt(x):
    return f'{x:.3f}'.replace('-', '−')


def pct(x):
    return f'{100*x:.2f}%'


def note(s):
    return f'<p class="ta-note">{s}</p>'


def sub(s):
    return f'<div class="ta-sub">{s}</div>'


def figure(name, kicker, title, intro, body, source):
    return f'''<figure class="ta-figure ta-{name}" lang="zh-Hant-TW">
<figcaption><span class="ta-kicker">{kicker}</span>
<strong class="ta-title">{title}</strong><p>{intro}</p></figcaption>
{body}
<p class="ta-source">資料來源　{source}</p>
</figure>'''


def table(caption, headers, rows, widths=None):
    cols='' if widths is None else '<colgroup>'+''.join(f'<col style="width:{w}%">' for w in widths)+'</colgroup>'
    head=''.join(f'<th scope="col">{h}</th>' for h in headers)
    body=''.join(f'<tr><th scope="row">{row[0]}</th>'+''.join(f'<td>{x}</td>' for x in row[1:])+'</tr>\n' for row in rows)
    return f'<table><caption>{caption}</caption>{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def details(label, body, repeat=True):
    cls=' class="ta-repeat"' if repeat else ''
    return f'<details{cls}><summary>{label}</summary>{body}</details>'


def strip(width):
    assert 0<=width<=1
    return f'<span class="ta-strip" aria-hidden="true"><i style="width:{width*100:.5f}%"></i></span>'


def scale(values):
    return '<div class="ta-scale" aria-hidden="true">'+''.join(f'<span>{x}</span>' for x in values)+'</div>'


def span(a,b):
    return f'left:{a:.5f}%;width:{b-a:.5f}%'


def lineage(d):
    models=d['models']
    labels={m['tag']:e(m['label']) for m in models}
    neg=[c for c in d['controls'] if c['kind']=='independent']
    pos=next(c for c in d['controls'] if c['kind']=='child')
    lo=min(c['low'] for c in neg)
    hi=max(c['high'] for c in neg)
    assert all(lo<=m['median']<=hi for m in models)
    def x(v):
        assert -.05 <= v <= .90
        return (v+.05)/.95*100
    bands=(f'<i class="ta-band" style="{span(x(lo),x(hi))}"></i>'
           f'<i class="ta-band ta-child" style="{span(x(pos["low"]),x(pos["high"]))}"></i>')
    out=f'''<div class="ta-key"><span>獨立微調　{fmt(lo)} 至 {fmt(hi)}</span><span class="ta-hatch">已知接續微調　{fmt(pos['low'])} 至 {fmt(pos['high'])}</span></div>'''
    out+=note(f'底紋是對照組各層的最小值到最大值。每一點是同一對模型 {d["layers"]} 層的中位數，越靠右表示調整方向越相近。')
    for m in models+[pos]:
        iscontrol=m is pos
        name='已知接續微調對照' if iscontrol else e(m['label'])
        cls=' ta-control' if iscontrol else ''
        out+=f'''<div class="ta-line{cls}"><span>{name}</span>
<span class="ta-track" aria-hidden="true">{bands}<i class="ta-dot" style="--x:{x(m['median']):.5f}%"></i></span>
<b class="ta-num">{fmt(m['median'])}</b></div>'''
    out+='<div class="ta-line">'+scale(['−0.05','差分餘弦','0.90'])+'</div>'
    out+=note('兩組獨立微調與一組接續微調只供比較。部分候選的個別層超出獨立微調範圍，這些區間不能用來判定所有模型的血緣。')
    rows=[[e(m['repo']),f'{m["median"]:.5f}',fmt(m['low'])+' 至 '+fmt(m['high'])] for m in models]
    for c in d['controls']:
        kind='接續微調' if c['kind']=='child' else '獨立微調'
        rows.append([kind+'<br>'+labels[c['left']]+' 與 '+labels[c['right']],f'{c["median"]:.5f}',fmt(c['low'])+' 至 '+fmt(c['high'])])
    more=table('各候選與數產署模型的逐層比較，末三列為對照',['模型庫或對照組','中位數','各層範圍'],rows,[46,24,30])
    more+=note(f'另有 {e(d["alias"])} 與聯發科的 Breeze-ASR-26 權重相同，只列一次。ouob 是第三方轉檔，原版須申請存取。')
    more+=table('另一種算法，僅合併解碼器權重後比對',['候選','合併差分餘弦'],[[e(m['label']),fmt(m['decoder'])] for m in models if m['decoder'] is not None])
    more+=note(f'此表只列原始鑑識有完整配對的六組。數產署相對 {e(d["base"])} 的全模型位移為 {100*d["delta"]:.3f}%，位移大小與調整方向是不同指標。')
    out+=details('查看各層範圍、對照配對與解碼器複核',more,False)
    s=d['screen']
    out+=sub('擴大搜尋，另用少數權重初篩')
    out+=note('從 Hugging Face 搜尋到的候選庫逐步篩選。數字為模型庫數量。')
    out+='<div class="ta-flow">'+''.join(f'<div><b>{s[k]:,}</b><small>{label}</small></div>' for k,label in
        [('found','候選庫'),('ok','可比較'),('selected','v2 微調'),('valid','有效值')])+'</div>'
    def probe(a,b,mid=None):
        def point(value):
            assert -.05 <= value <= 1
            return 100*(value+.05)/1.05
        mark='' if mid is None else f'<i class="ta-dot" style="--x:{point(mid)}%"></i>'
        return f'<div class="ta-track" aria-hidden="true"><i class="ta-ci" style="{span(point(a),point(b))}"></i>{mark}</div>'
    out+=f'''<div class="ta-between"><b>數產署對受測微調版</b><span>{fmt(s['low'])} 至 {fmt(s['high'])}</span></div>
{probe(s['low'],s['high'],s['median'])}
<div class="ta-between"><b>Breeze-ASR-25 對 {s['childN']} 個已知衍生版</b><span>{fmt(s['childLow'])} 至 {fmt(s['childHigh'])}</span></div>
{probe(s['childLow'],s['childHigh'])}'''+scale(['−0.05','1.00'])
    out+=note(f'初篩以 28 個張量比對。這裡只看其中一個解碼器注意力矩陣。圓點為中位數 {fmt(s["median"])}，{s["selected"]-s["valid"]} 個無有效值。這項初篩未涵蓋所有模型，也不能與前圖的逐層中位數混用。')
    out+=details('查看初篩資料表',table('Hugging Face 初篩與探針對照',['比對範圍','數量','解碼器探針'],[
        ['候選庫',s['found'],'—'],['探針比較成功',s['ok'],'—'],['large-v2 微調版',s['selected'],'—'],
        ['可計算的微調版',s['valid'],f'{fmt(s["low"])} 至 {fmt(s["high"])}，中位數 {fmt(s["median"])}'],
        ['已知衍生版',s['childN'],f'{fmt(s["childLow"])} 至 {fmt(s["childHigh"])}']],[40,17,43]))
    return figure('lineage','權重來源　／　逐層比對',f'{len(models)} 組候選的中位數都落在獨立微調對照範圍',
        '先扣掉共同基底 Whisper large-v2，再看各模型改動的方向。這次比對沒找到數產署模型直接沿用某一組候選權重的證據。',out,
        '權重鑑識第 5 至 7 節、獨立查核增補版第 3 節。')


def provenance(d):
    groups={'hf':'Hugging Face 範例衍生','voice':'VoiceStreamAI 衍生','other':'未找到上游'}
    files=d['files']
    total=sum(f['lines'] for f in files)
    grouped={k:sorted([f for f in files if f['group']==k],key=lambda f:-(f['ratio'] if f['ratio'] is not None else -1)) for k in groups}
    stack=legend=lists=''
    overview=[]
    rows=[]
    for k,label in groups.items():
        items=grouped[k]
        n=sum(f['lines'] for f in items)
        share=f'{n/total:.1%}'
        stack+=f'<i class="ta-{k}" style="width:{n/total*100:.6f}%"></i>'
        legend+=f'<div>{label} <b>{share}</b><small>{len(items)} 檔 · {n:,} 行</small></div>'
        overview.append([label,f'{len(items)} 檔，{n:,} 行<br>{share}',e(d['notices'][k])])
        lists+=sub(label)+note(e(d['notices'][k]))
        for f in items:
            name=e(f['path'].removeprefix('api/stt_streaming/src/'))
            r=f['ratio']
            score=fmt(r) if r is not None else '未量測'
            bar=strip(r) if r is not None else '<span></span>'
            lists+=f'<div class="ta-file ta-{k}"><span>{name}</span>{bar}<span class="ta-num">{score}</span></div>'
            rows.append([e(f['path']),label,f['lines'],score])
    out=f'<div aria-hidden="true" class="ta-stack">{stack}</div><div class="ta-groups">{legend}</div>'
    out+=note('同名比對的 12 檔加上沿用語言代碼表的 utils.py，共 13 檔歸入 VoiceStreamAI。混合改寫的檔案整份歸類。這些比例不能換算為複製行數、原創程度或開發工時。')
    out+=sub('逐檔比對與授權標示')
    out+=note('線條越長，非空行的排列越相似。1 代表比對後完全相同。串流檔名省略 api/stt_streaming/src/。')
    out+=lists
    out+=note(f'訓練腳本另按詞元比對，相似度為 {d["tokenRatio"]:.3f}，上游範例有 {d["upstreamRetention"]:.1%} 的詞元依序保留。兩者分母不同。')
    out+=note('串流模組取上游歷史版本的最佳匹配。faster_whisper_asr.py 只沿用類別名與介面，內容已重寫。未找到上游的檔案也列出與 VoiceStreamAI 的比對值。授權標示僅列查核所見。')
    out+=details('查看完整路徑、行數和相似度',table('依整份檔案歸類',['推定來源','規模','授權標示'],overview)+
                 table('Python 非空檔案',['檔案','歸類','行數','行相似度'],rows,[42,24,14,20]))
    return figure('provenance','程式來源　／　Python','哪些檔案看得出開源專案的痕跡？',
        f'這個版本有 {len(files)} 個非空 Python 檔，共 {total:,} 個非空行。依檔案可辨認的來源分組，再加總各組行數（含註解）。',out,
        f'程式來源查核、相似度量測及原始專案 {e(d["commit"][:7])}。')


def benchmark(d):
    out=note('點是整批錯誤率，橫線是 95% 信賴區間。◆ 代表數產署模型，● 代表其他模型。各圖刻度不同，請在同一語言內比較。')
    totals=[]
    for p in d['panels']:
        synthetic=p['origin']=='tts_synthetic'
        title=f'{e(p["label"])}　{e(p["metric"])}'
        cells=p['cells']
        high=max([c['ci95'][1]*100 for c in cells if c['rate'] is not None]+[1])
        step=next((v for v in [1,2.5,5,10,15,20,25,30,40,50,75,100] if 4*v>=high),math.ceil(high/4))
        top=step*4
        out+=f'<div class="ta-block ta-panel"><div class="ta-between"><strong>{title}</strong><span>測試集 N = {p["expected"]:,} 句</span></div>'
        if p['lang']=='zhtw':
            out+=note('示範測試集與訓練集有重複的句子，分數未必能代表模型碰到新句子時的表現。')
        if p['lang']=='hokkien':
            out+=note('參考文字採台語漢字。即使意思相近，寫成華語也可能算錯。')
        if synthetic:
            out+=f'<div class="ta-warning"><strong>小樣本・全為合成語音</strong><br>只有 {p["expected"]} 句，參考文字為華語，無法推估真人客語的辨識表現。</div>'
        for c in cells:
            subject=c['model']=='taiwan-tongues-v1.0'
            cls=' ta-subject' if subject else ''
            label='數產署 v1.0' if subject else e(c['label'])
            if c.get('placeholder'):
                assert c['rate'] is None and c['ci95'] is None and c['n'] is None
                out+=f'<div class="ta-interval{cls}"><span>{label}</span><span class="ta-missing"></span><span class="ta-missing">待完成</span></div>'
                totals.append([title,e(c['label']),'待完成','—'])
                continue
            lo,hi=c['ci95']
            rate=c['rate']
            assert 0<=lo<=hi and 0<=rate*100<=top
            ci=f'{pct(lo)}–{pct(hi)}'
            n='' if c['n']==p['expected'] else f'（N = {c["n"]}）'
            out+=f'''<div class="ta-interval{cls}"><span>{label}{n}</span>
<span class="ta-track" aria-hidden="true"><i class="ta-ci" style="{span(lo*10000/top,hi*10000/top)}"></i><i class="ta-dot" style="--x:{rate*10000/top:.5f}%"></i></span>
<span><b>{pct(rate)}</b><small>{ci}</small></span></div>'''
            totals.append([title,e(c['label']),f'{pct(rate)}<br>{ci}',f'{c["n"]:,}'])
        out+='<div class="ta-interval">'+scale([f'{i*step:g}%' for i in range(5)])+'</div></div>'
    out+=note(f'各模型都使用相同解碼設定。依句子重抽 {d["nBoot"]:,} 次估計區間。多辨識出的字詞也算錯，因此錯誤率可能超過 100%。')
    if any(c.get('placeholder') for p in d['panels'] for c in p['cells']):
        out+=note('「待完成」表示缺少完整測試結果，不計分。')
    out+=details('查看四語數值表',table('相同解碼設定下的錯誤率，客語為合成語音',['語言','模型','錯誤率與 95% 信賴區間','句數'],totals,[18,30,35,17]))
    heading='辨識實測　／　示範測試集'
    if d['source']!='summary.json':
        heading+='　·　期中結果'
    return figure('benchmark',heading,'同一批錄音，四個模型各錯多少？',
        '國語、台語、客語按字計算錯誤率（CER），英語按詞計算（WER）。數值越低，辨識結果越接近參考文字。',out,
        '示範語料測試集，test/common。國語、台語與英語取自 Common Voice 22.0，客語由語音合成模型產生。')


def spending(d):
    groups=d['groups']
    total=sum(g['ntd'] for g in groups)
    n=sum(g['count'] for g in groups)
    ref=d['reference']
    maximum=max(g['ntd'] for g in groups+[ref])
    out=f'<div class="ta-big">{total:,} 元</div>'
    out+=note(f'含 {n-d["aiCount"]} 件語料、典藏與資料庫案，以及 {d["aiCount"]} 件族語 AI 案。後者共 {d["aiNTD"]:,} 元。')
    rows=[]
    for g in groups:
        label=e(g['name'])
        value=f'{g["ntd"]:,} 元'
        out+=f'''<div class="ta-cost"><div class="ta-between"><span>{label}　<small>{g['count']} 案</small></span>
<b>{value}</b></div>{strip(g['ntd']/maximum)}</div>'''
        rows.append([label,g['count'],value])
    out+=f'''<div class="ta-ref"><strong class="ta-red">另列比較，不計入上方合計</strong>
<div class="ta-cost"><div class="ta-between"><span>{e(ref['name'])}</span><b>{ref['ntd']:,} 元</b></div>
{strip(ref['ntd']/maximum)}</div>
<p>依數產署回函，這筆分包涵蓋四語辨識模型及場域實證，交付項目不含語音資料集。</p></div>'''
    out+=note('橫條均從零起算，依新臺幣金額等比例繪製。部分合約跨至 2028 年，尚無法確認政府實付總額或語音標註費用。')
    out+=details('查看金額與件數',table('主案合約與決標金額',['機關或體系','件數','新臺幣'],rows+[['主案合計',n,f'{total:,} 元']],[40,16,44])+
                 table('未列入主案合計',['對照項目','分包金額'],[[e(ref['name']),f'{ref["ntd"]:,} 元']]))
    return figure('spending','經費背景　／　新臺幣',f'{n} 件語料相關主案，金額合計約 {total/1e8:.2f} 億元',
        f'調查涵蓋 {d["years"][0]} 至 {d["years"][1]} 年簽約或決標的案件。數產署語音轉文字服務分包另列。',out,
        f'<a href="https://taiwan-speech-data.weiren.chatgpt.site/">台灣語音語料調查</a>主表及數產署回函（{e(ref["letter"])}）。')


def timeline(d):
    out='<ol class="ta-events" role="list">'
    rows=[]
    for r in d['events']:
        date=e(r['date'])
        when=f'<time datetime="{date}">{date}</time>'
        if r.get('end'):
            end=e(r['end'])
            when+=f' 至 <time datetime="{end}">{end[-2:]} 日</time>'
        kind='回函說法' if r['type']=='reply' else '版本紀錄'
        label=kind+' · '+e(r['category'])
        out+=f'''<li class="ta-{e(r["type"])}"><div class="ta-date">{when}<br><small>{label}</small></div>
<div class="ta-when"><b>{e(r['title'])}</b><p>{e(r['detail'])}</p><small>{e(r['source'])}</small></div></li>'''
        rows.append([when,e(r['title'])+'<br>'+e(r['detail']),label+'<br>'+e(r['source'])])
    out+='</ol>'+details('查看日期與來源表',table('公開版本與機關陳述',['日期','事件','查核依據'],rows,[25,45,30]))
    return figure('timeline','公開紀錄　／　依時間排序','從「預訓練資料」到「示範語料」',
        '數產署回函說 12 月 3 日下架，國語資料庫則在 4 日留下撤檔紀錄。下列日期分別採用兩種來源，無法據此判定網站何時停止對外提供下載。',out,
        '模型與國語資料庫提交紀錄、GitHub 授權變更、數產署 2026 年 12 月 18 日回函。')


def evidence(d):
    out=''
    rows=[]
    for g in d['grades']:
        badge=f'<span class="ta-badge" data-grade="{e(g["key"])}">{e(g["label"])}</span>'
        out+=f'''<div class="ta-grade">{badge}<div><b>{e(g["definition"])}</b><p>{e(g["example"])}</p></div></div>'''
        rows.append([e(g['label']),e(g['definition']),e(g['example'])])
    limit=d['limit']
    out+=f'''<aside class="ta-limit" aria-label="{e(limit['title'])}"><strong>{e(limit['title'])}</strong>
<p>{e(limit['gap'])}{e(limit['checked'])}</p><p>{e(limit['need'])}</p></aside>'''
    out+=details('查看證據分級表',table('各等級的意義與例子',['標示','意義','例子'],rows,[26,35,39]))
    return figure('evidence','閱讀指引　／　證據等級','這句話有多少證據支持？',
        '標示只適用於緊接著的說法。能核對一份回函寫了什麼，與能確認廠商如何履約，是兩個不同的問題。',out,
        '權重來源、微調規模與公開腳本查核報告。')


CHARTS={f.__name__:f for f in (lineage,provenance,benchmark,spending,timeline,evidence)}
TITLES=['權重來源','程式來源','辨識實測','經費背景','公開紀錄','證據分級']


def render(name):
    data=json.loads((COMPONENTS/name/'data.json').read_text())
    return CHARTS[name](data)


if __name__=='__main__':
    for name,title in zip(CHARTS,TITLES):
        html=f'''<!doctype html>
<html lang="zh-Hant-TW"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}｜Taiwan Tongues ASR CE 獨立查核</title>
<style>{DEMO}\n{CSS}</style></head>
<body><main>{render(name)}</main></body></html>'''
        (COMPONENTS/name/'index.html').write_text(html,encoding='utf8')

    sections=[]
    art={'lineage':'lineage','benchmark':'listening','timeline':'archive'}
    def picture(name):
        width=1536 if name=='hero' else 1280
        return (f'<picture><source srcset="images/{name}.webp" type="image/webp">'
                f'<img src="images/{name}.png" alt="" width="{width}" height="{width//2}"></picture>')
    links=[]
    for name,title in zip(CHARTS,TITLES):
        links.append(f'<a href="#{name}">{title}</a>')
        decor=picture(art[name]) if name in art else ''
        sections.append(f'<section id="{name}"><h2>{title}</h2>{decor}{render(name)}'
                        f'<div class="tools"><a href="components/{name}/index.html">單獨查看</a>　'
                        f'<a href="components/{name}/data.json">資料 JSON</a>　<a href="#top">回頁首 ↑</a></div></section>')
    (ROOT/'index.html').write_text(f'''<!doctype html>
<html lang="zh-Hant-TW"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Taiwan Tongues ASR CE｜獨立查核圖表預覽</title>
<style>{DEMO}
h1,h2{{line-height:1.35;text-wrap:balance}}h1{{font-size:clamp(1.6rem,4vw,2.3rem);margin:.35em 0}}
a{{color:#9a3412;text-underline-offset:.25em}}nav,.tools{{display:flex;gap:.4em 1.2em;flex-wrap:wrap}}
nav a,.tools a{{display:inline-flex;align-items:center;min-height:44px}}
picture img{{width:100%;height:auto;display:block;margin:.75em 0}}section{{margin:3.5em 0}}
section picture img{{max-height:18rem;object-fit:contain;background:#fafaf7}}
section#timeline picture img,section#lineage picture img{{object-fit:cover;aspect-ratio:3.5}}
main>p:first-child{{margin:2rem 0 0;font-weight:700}}.tools{{justify-content:flex-end;font-size:.9em}}
@media(prefers-color-scheme:dark){{a{{color:#fb923c}}}}
@media print{{nav,.tools,picture{{display:none}}}}
</style><link rel="stylesheet" href="audit.css"></head>
<body><main id="top"><p>獨立查核　／　圖表預覽</p><h1>Taiwan Tongues ASR CE</h1>
<nav aria-label="跳到圖表">{''.join(links)}</nav>{picture('hero')}
<small>插圖由 AI 生成，僅供裝飾。各圖下方可展開資料表。</small>
{''.join(sections)}</main></body></html>''',encoding='utf8')
