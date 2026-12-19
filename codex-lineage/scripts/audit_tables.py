"""Verify result integrity and generate compact publication tables without model downloads."""
from inventory import *
from collections import defaultdict, Counter
import math,statistics
def read(name):
    with (out/name).open() as f: return list(csv.DictReader(f,delimiter='\t'))
def main():
    blobs=[]
    for r in read('inventory.tsv'):
        f=out/(r['tag']+'_'+r['file']+'.sha256')
        if not f.exists():continue
        h=f.read_text().split()[0]
        assert h==r['cache_blob']
        blobs.append(dict(tag=r['tag'],repo=r['repo'],rev=r['revision'],file=r['file'],bytes=r['bytes'],sha256=h))
    rows('weight_hashes.tsv',blobs)
    checks={x['tag']:x['fp16_canonical_hash'] for x in read('canonical.tsv')}
    assert checks['HF']==checks['CT']!=checks['V2']==checks['SY']
    assert len(blobs)==16
    sample=read('projection.tsv')[0]
    assert sample['eq']==sample['n']=='66387200'
    rows_in=[]
    for mode in ['full','extended','taiwan']:
        tab=read(mode+'_tensors.tsv')
        by_pair=defaultdict(list)
        for r in tab:by_pair[r['left'],r['right']].append(r)
        assert len(by_pair)==(28 if mode=='taiwan' else 21)
        for pair,data in by_pair.items():
            assert len({r['tensor'] for r in data})==len(data)==1259
            assert sum(int(r['n']) for r in data)==1543304960
            if pair in [('HF','CT'),('V2','SY')]:assert all(r['eq']==r['n'] for r in data)
            if pair==('V2','HF'):
                assert [r['tensor'] for r in data if r['eq']==r['n']]==['model.encoder.embed_positions.weight']
        rows_in+=read(mode+'_summary.tsv')
    groups={}
    for r in rows_in:
        key=(r['left'],r['right'],r['scope'])
        if key in groups:
            for col in ['n','eq','identical','rel_base','cos','diff_sq']:
                assert groups[key][col]==r[col] or math.isclose(float(groups[key][col]),float(r[col]),rel_tol=1e-10,abs_tol=1e-13)
        groups[key]=r
    rows('pairs.tsv',[r for k,r in groups.items() if k[2]=='all'])
    layer=read('taiwan_layers.tsv')
    ranges=[]
    for a,b,g in groups:
        if g!='all' or a=='V2' or 'V1' in (a,b) or 'SY' in (a,b):continue
        vals=[(float(r['cos']),r['scope']) for r in layer if (r['left'],r['right'])==(a,b) and r['cos']]
        if len(vals)!=64:continue
        ranges.append(dict(left=a,right=b,n=len(vals),min_cos=min(vals)[0],min_layer=min(vals)[1],median=statistics.median(t[0] for t in vals),max_cos=max(vals)[0],max_layer=max(vals)[1],positive=sum(t[0]>0 for t in vals)))
    rows('ranges.tsv',ranges)
    ls=read('listings.tsv')+read('listings_search.tsv')
    ids={r['id'] for r in ls}
    stats=dict(raw_rows=len(ls),unique_listed_ids=len(ids),whisper_named=sum('whisper' in a.lower() for a in ids),whisper_large_v2_named=sum(bool(re.search('whisper[-_]large[-_]?v2',a,re.I)) for a in ids),web_listing_pages=len(set(r['source'] for r in ls)),manual_ids=len(read('candidates_initial.tsv')),sha256_checked_files=len(blobs),sum_file_bytes=sum(int(r['bytes']) for r in blobs))
    external=[]
    for r in read('search_blobs.tsv')+read('hub_blobs.tsv')+read('commit_weights.tsv'):
        url=r.get('url',r.get('source'))
        repo='/'.join(url.split('/')[3:5])
        if repo.startswith('adi-gov-tw/'):continue
        assert len(r['sha256'])==64
        external.append((repo,url,r['sha256']))
    stats.update(distinct_other_repos_with_pointers=len({r[0] for r in external}),other_pointer_sha_values=len({r[2] for r in external}),matches_adi=sum(h in {v['sha256'] for v in blobs if v['tag'] in ['CT','HF']} for h in set(r[2] for r in external)))
    (out/'coverage.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':main()
