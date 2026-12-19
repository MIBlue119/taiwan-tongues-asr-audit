"""Render the two measurements used in the report as a standalone SVG."""
from common import *
from xml.etree import ElementTree as ET
ink='#182c42';sea='#006f75';red='#b64524';grid='#dde5eb'
root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1040 420',width='1040',height='420')
ET.SubElement(root,'rect',width='1040',height='420',fill='white')
def line(x,y,X,Y,c=grid,w=1):
    ET.SubElement(root,'line',x1=str(x),x2=str(X),y1=str(y),y2=str(Y),stroke=c,**{'stroke-width':str(w)})
def label(x,y,s,size=16,c=ink,align='start',bold='400'):
    ET.SubElement(root,'text',x=str(x),y=str(y),fill=c,**{'font-size':str(size),'text-anchor':align,'font-family':'sans-serif','font-weight':bold}).text=s
def dot(x,y,c,r=6):
    ET.SubElement(root,'circle',cx=str(x),cy=str(y),r=str(r),fill=c)
label(38,37,'相同步數與學習率，權重位移仍相差逾三倍',20,ink,bold='700')
label(38,68,'名目峰值學習率 × 步數',16)
m={r['model']:r for r in load('calibration')}
X=lambda v:90+v*12000
Y=lambda v:326-1060*v
for val in [0,.05,.10,.15,.20]:
    y=Y(val); line(90,y,490,y); label(77,y+5,f'{val:.2f}',14,ink,'end')
for i in range(4):
    x=X(i/100); label(x,349,str(i)+'%',14,ink,'middle')
for k in ('TH','TW','SH','B25'):
    x=X(float(m[k]['all']));y=Y(float(m[k]['peak_steps']))
    dot(x,y,sea);label(x,y-14,k,15,sea,'middle','700')
x=X(float(m['HF']['all']));line(x,100,x,326,red,2)
label(x-9,159,'ADI 2.98%',15,red,'end','700');label(x-9,183,'步數未知',15,red,'end')
label(275,389,'全模型相對位移',17,ink,'middle')
line(520,30,520,390)
label(549,37,'只看逐字稿中出現過的 token',20,ink,bold='700')
label(549,68,'示範詞頻與嵌入位移的 Spearman ρ',16)
X=lambda v:742+v*610
for v in [-.2,-.1,0,.1,.2,.3,.4]:
    x=X(v);line(x,97,x,319,ink if v==0 else grid);label(x,344,f'{v:.1f}',14,ink,'middle')
for j,(l,name) in enumerate(zip(langs,['國語','英語','台語','客語'])):
    r=next(r for r in load('correlations') if r['case']=='raw' and r['scope']=='seen' and r['lang']==l)
    y=125+54*j;label(552,y+5,name)
    for k,offset,c in [('HF',-8,sea),('SYN',8,red)]:
        v=float(r[k]);line(X(0),y+offset,X(v),y+offset,c,3);dot(X(v),y+offset,c,5)
dot(650,384,sea);label(665,390,'ADI');dot(735,384,red);label(750,390,'合成對照（一步）')
ET.ElementTree(root).write(OUT/'evidence.svg',encoding='utf-8')
