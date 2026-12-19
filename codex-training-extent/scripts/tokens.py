from common import *
import numpy as np,regex as re,json
from scipy.stats import spearmanr,rankdata
from tokenizers import Tokenizer
from opencc import OpenCC
tok=Tokenizer.from_file(str(path('HF')/'tokenizer.json'))
N=tok.get_vocab_size()
ids=np.arange(N)
ordinary=ids<50257
stamp=ids>=50364
def dec(i):return tok.decode([int(i)],skip_special_tokens=False)
def printable(s):return json.dumps(s,ensure_ascii=False)
ss=[dec(i) for i in ids]
tc=OpenCC('s2t'); sc=OpenCC('t2s')
def classify(i):
    s=ss[i].strip()
    if stamp[i]:return 'timestamp'
    if 50259<=i<=50357:return 'language'
    if not ordinary[i]:return 'special'
    if '\ufffd' in s:return 'byte_or_replacement'
    if re.fullmatch(r'\p{Han}+',s):
        if len(s)>1:return 'Han_multi'
        if s in '零〇一二兩三四五六七八九十百千萬億兆':return 'Han_numeral'
        if sc.convert(s)!=s and tc.convert(s)==s:return 'Han_T'
        if tc.convert(s)!=s and sc.convert(s)==s:return 'Han_S'
        return 'Han_shared'
    if re.fullmatch('[0-9]+',s):return 'digits'
    if re.fullmatch('[a-zA-Z]+',s):return 'ascii_space' if ss[i].startswith(' ') else 'ascii'
    if re.fullmatch(r'\p{P}+',s):return 'punct'
    if re.fullmatch(r'[\p{Latin}\p{M}]+',s):return 'other_latin'
    return 'other'
group=np.array([classify(i) for i in ids])
cnt=np.loadtxt(OUT/'demo_counts.tsv',skiprows=1,dtype=int)[:,1:]
raw=cnt[:,::2]
demo=raw.sum(1)
cols=[*models,'SYN']
values={k:np.loadtxt(OUT/f'rows_{k}.tsv',skiprows=1)[:,1] for k in cols}
proj=np.loadtxt(OUT/'token_projection.tsv',skiprows=1)
d=values['HF']
per=100*rankdata(d)/N
# Robust descriptive screen by contiguous ordinary ID blocks, not a hypothesis test.
local=np.zeros(N)
blocks=[]
for start in range(0,50257,512):
    sl=slice(start,min(start+512,50257))
    b=d[sl];med=np.median(b);mad=np.median(abs(b-med))
    local[sl]=(b-med)/(1.4826*mad)
    blocks.append(dict(start=start,n=len(b),median=med,mad=mad,top1=sum(per[sl]>99)))
save('blocks',blocks)
def token(i):
    return dict(id=i,decoded=printable(ss[i]),piece=printable(tok.id_to_token(int(i))),group=group[i],pctl=per[i],block_z=local[i] if ordinary[i] else '',**{k:v[i] for k,v in values.items()},mean_cos=proj[i,1],orth=proj[i,2],**dict(zip(langs,raw[i])))
save('tokens',(token(i) for i in ids))
groups={'all':ids>=0,'ordinary':ordinary,**{g:group==g for g in sorted(set(group))},'union':demo>0,'outside':ordinary&(demo==0),'Han':np.char.startswith(group,'Han_')}
stats=[]
for k,y in values.items():
    for g,ix in groups.items():
        r=y[ix];v=np.percentile(r,[0,10,25,50,75,90,95,99,100])
        stats.append(dict(model=k,group=g,n=len(r),changed=sum(r>0),**dict(zip('min q10 q25 median q75 q90 q95 q99 max'.split(),v)),
            over_ts95=sum(r>np.percentile(y[stamp],95)),over_ord99=sum(r>np.percentile(y[ordinary],99)),
            block3=sum(ix&(local>3)) if k=='HF' else '',median_cos=np.median(proj[ix,1]) if k=='HF' else ''))
save('token_stats',stats)
samples=[]
def examples(label,ix,x,n=12):
    for i in np.where(ix)[0][np.argsort(x[ix])[::-1][:n]]:samples.append(dict(selection=label,**token(i)))
for g,ix in groups.items():examples(g,ix,d)
examples('local',ordinary,local)
examples('top_no_demo_local',ordinary&(demo==0),local)
examples('special_all',(~ordinary)&(~stamp),d,120)
cor=[];freq=[]
for case,cs in [('raw',raw),('lower',cnt[:,1::2])]:
    for lang,z in zip(langs,cs.T):
        seen=z>0
        if case=='raw':
            examples(lang+'_top_frequency',seen,z)
            examples(lang+'_never',ordinary&~seen,d)
            top=np.argsort(-z,kind='stable')[:100]
            ix=np.isin(ids,top)
            examples(lang+'_frequent_small',ix,-d)
            freq.append(dict(lang=lang,n=len(top),zero=sum(d[top]==0),below_vocab_median=sum(per[top]<50),below_q10=sum(per[top]<10),min_id=top[d[top].argmin()],min_per=per[top].min(),median_per=np.median(per[top])))
        for scope,ix in [('ordinary',ordinary),('seen',seen),('Han_seen',seen&groups['Han']),('ascii_seen',seen&np.isin(group,['ascii','ascii_space'])),('seen_10plus',z>=10)]:
            if ix.sum()<10:continue
            rec=dict(lang=lang,case=case,scope=scope,n=ix.sum())
            for k,y in dict(**values,cos=proj[:,1],orth=proj[:,2],local=local).items():
                rec[k]=spearmanr(z[ix],y[ix]).statistic if np.ptp(y[ix])>0 else ''
            cor.append(rec)
save('correlations',cor);save('frequent',freq);save('examples',samples)
chars={int(r['codepoint']):int(r['count']) for r in load('demo_chars')}
probe=[]
for s in dict.fromkeys(list('佇欲毋袂遐遮𪜶𠢕𠊎佢恁仔个臺台灣湾國国語语學学說说這这會会還还數数一二三十零0123456789，。！？、,.?!āáàâǎēéêīíîōóòôūúûńǹḿⁿ\u030d\u0358\u0301')+['o͘','a̍','ng','ts','ch','Tâi-lô','Peh-ōe-jī','<|zh|>','<|en|>','<|translate|>','<|transcribe|>','<|notimestamps|>','<|startoftranscript|>','<|endoftext|>','<|0.00|>','<|30.00|>']):
    ii=tok.encode(s,add_special_tokens=False).ids
    assert tok.decode(ii,skip_special_tokens=False)==s
    for i in ii:probe.append(dict(probe=s,parts=len(ii),literal_demo_occurrences=chars.get(ord(s),0) if len(s)==1 else '',**token(i)))
save('probes',probe)
save('diagnostics',[dict(n=N,top1=sum(per>99),top1_in_block=sum((per>99)&(ids>=32768)&(ids<34816)),out_of_demo_ordinary=sum((demo==0)&ordinary),no_demo_above99=sum((demo==0)&ordinary&(per>99)),ts95=np.percentile(d[stamp],95),above_ts95=sum(d[ordinary]>np.percentile(d[stamp],95)),numeric_zero=sum(d==0),changed_frac=sum(d>0)/N,block3=sum(local>3),union=sum(demo>0),n_texts=sum(int(r['n']) for r in load('demo_stats') if r['mode']=='raw'))])
