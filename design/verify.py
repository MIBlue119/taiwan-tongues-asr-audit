"""Validate offline demos. Add --browser for a Playwright Chromium smoke test."""
import os
from pathlib import Path
import json
import subprocess
import tempfile
import sys
from build import COMPONENTS, ROOT, CHARTS, render

try:
    import html5lib
except ImportError:
    from tensorboard._vendor import html5lib
from PIL import Image

overview = (ROOT / 'index.html').read_text()
for name in CHARTS:
    folder=COMPONENTS/name
    html=(folder/'index.html').read_text()
    assert render(name) in html and render(name) in overview
    assert (folder / 'README.md').is_file()
    assert f'components/{name}/data.json' in overview
    assert f'components/{name}/index.html' in overview
    assert (ROOT / 'audit.css').read_text() in html
    doc=html5lib.HTMLParser(strict=True,namespaceHTMLElements=False).parse(html)
    assert len(doc.findall('.//figure'))==1
    assert not doc.findall('.//script') and not doc.findall('.//link')
    assert doc.findall('.//table')
    assert all(t.find('caption') is not None for t in doc.iter('table'))
    assert all(h.get('scope') in ['col','row'] for h in doc.iter('th'))
    assert all(d.find('summary') is not None for d in doc.iter('details'))
    print(name,'HTML and JSON OK')
html5lib.HTMLParser(strict=True).parse(overview)
benchmark = json.loads((COMPONENTS / 'benchmark/data.json').read_text())
assert {p['lang'] for p in benchmark['panels']} == {'zhtw', 'hokkien', 'hakka', 'en'}
complete = 0
for p in benchmark['panels']:
    assert p['metric'] == ('WER' if p['lang'] == 'en' else 'CER')
    assert len({c['model'] for c in p['cells']}) == 4
    if p['lang'] == 'hakka':
        assert p['origin'] == 'tts_synthetic' and '全為合成語音' in overview
    for c in p['cells']:
        if c.get('placeholder'):
            assert c['rate'] is None and c['ci95'] is None and c['n'] is None
        else:
            assert 0 < c['n'] <= p['expected']
            assert 0 <= c['ci95'][0] <= c['ci95'][1] and c['rate'] >= 0
            complete += 1
print(f'Benchmark: {complete}/16 complete')
costs = json.loads((COMPONENTS / 'spending/data.json').read_text())
assert sum(row['ntd'] for row in costs['groups']) == 287695504
assert costs['reference']['ntd'] == 30000000
for name in ['hero','archive','lineage','listening']:
    for suffix in ['.webp','.png']:
        path=ROOT/'images'/(name+suffix)
        with Image.open(path) as im:
            im.load()
            assert im.width==im.height*2
        assert name!='hero' or path.stat().st_size<=250000
print('Preview and illustrations OK')
if '--browser' not in sys.argv:
    sys.exit(0)

from playwright.sync_api import sync_playwright
tmp = ROOT / '.tmp'
tmp.mkdir(exist_ok=True)
os.environ['TMPDIR']=str(tmp)
tempfile.tempdir=str(tmp)
browser_env=dict(os.environ, XDG_CACHE_HOME=str(tmp/'cache'), XDG_CONFIG_HOME=str(tmp/'config'),
                 HOME=str(tmp), TMPDIR=str(tmp))
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,env=browser_env,executable_path=os.environ.get("CHROME"),timeout=15000)
    print('Chromium',browser.version)
    page=browser.new_page(java_script_enabled=False)
    for name in CHARTS:
        folder=COMPONENTS/name
        demo=folder/'index.html'
        assert render(name) in demo.read_text()
        page.goto(demo.as_uri())
        assert page.locator('figure').count()==1
        assert page.locator('table').count()>=1
        assert page.locator('table:not(:has(caption)), th:not([scope])').count()==0
        print(name,end=' ',flush=True)
        for width,theme in [(360,'light'),(360,'dark'),(1280,'light'),(1280,'dark'),(320,'light')]:
            page.set_viewport_size({'width':width,'height':850})
            page.emulate_media(color_scheme=theme,media='screen')
            assert page.evaluate('document.documentElement.scrollWidth')<=width
            if width!=320:
                page.screenshot(path=tmp/f'{name}-{width}-{theme}.png',full_page=True)
            for s in page.locator('summary').all():
                s.focus()
                page.keyboard.press('Enter')
                assert s.evaluate('el=>el.parentElement.open')
            assert page.evaluate('document.documentElement.scrollWidth')<=width,(name,width)
            assert page.locator('table').evaluate_all('(tables)=>tables.every(t => t.clientWidth<=t.closest("figure").clientWidth+1)')
            if width==360 and theme=='light':
                page.screenshot(path=tmp/f'{name}-open.png',full_page=True)
            for s in page.locator('summary').all():
                s.focus()
                page.keyboard.press('Space')
                assert not s.evaluate('el=>el.parentElement.open')
        page.set_viewport_size({'width':1280,'height':900})
        page.emulate_media(media='print',color_scheme='dark')
        pdf=tmp/f'{name}.pdf'
        page.pdf(path=pdf,format='A4',margin={k:'13mm' for k in ['top','right','bottom','left']})
        plain=subprocess.check_output(['pdftotext',str(pdf),'-']).decode()
        assert len(plain)>130
        print('OK',plain.count('\x0c'),'pages',len(plain),'chars')
    browser.close()
