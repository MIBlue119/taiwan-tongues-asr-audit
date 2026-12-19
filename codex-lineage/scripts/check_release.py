"""Offline consistency checks, including scope, reduction, deduplication and direct recheck."""
from audit_tables import read, out
from inventory import rows
import csv, math, itertools, json, statistics
from collections import Counter
def main():
    cache=read('cache.tsv'); shas=read('weight_hashes.tsv'); pairs=read('joint_pairs.tsv')
    assert len(cache)==15 and len(shas)==16 and len(pairs)==78
    tags={r['tag'] for r in cache if r['compared']=='full'}
    candidates={'TH','TW','B25','SH','B26','NY','OU','XA'}
    assert tags==candidates|{'HF','CT','SY','V2','V1'}
    def shards(tag):return {x['file']:x['sha256'] for x in shas if x['tag']==tag}
    assert len(shards('NY'))==2 and shards('NY')==shards('B26')
    assert sum(int(r['bytes']) for r in shas)==61867822360
    assert len(read('training_args.tsv'))==21 and len(read('extra_checks.tsv'))==385
    assert {frozenset([r['left'],r['right']]) for r in pairs}=={frozenset(a) for a in itertools.combinations(tags,2)}
    eqpairs=sorted(f"{r['left']}-{r['right']}" for r in pairs if r['eq']==r['n'])
    assert eqpairs==['B26-NY','HF-CT','V2-SY']
    for r in pairs:
        assert (r['n'],r['compared'],r['skipped_incompatible'],r['shared_rows'])==('1543304960','1259','0','51865')
    layers=read('joint_layers.tsv')
    assert len(layers)==78*64
    def select_cohort(cohort):
        return [r for r in layers if 'HF' in (r['left'],r['right']) and (r['left'] in cohort or r['right'] in cohort)]
    bytag={x['tag']:x for x in read('adi_summary.tsv')}
    assert set(bytag)==tags-{'HF'}
    def checks():
        for name,group in [('Taiwan',candidates),('external',tags-{'HF','CT'}),('same_release',{'CT'})]:
            ls=select_cohort(group)
            assert len(ls)==len(group)*64
            dist=[float(r['rel_left'] if r['left']=='HF' else r['rel_right']) for r in ls]
            nnear=sum(d<1e-4 for d in dist);nhalf=sum(float(x['rel_adi_after_fp16'])<1e-4 for x in ls)
            bits=sum(int(x['native_bit_identical']) for x in ls)
            neq=sum(x['eq']==x['n'] for x in ls)
            assert nnear==nhalf==neq==bits==(64 if name=='same_release' else 0)
            yield dict(cohort=name,repos=len(group),layer_pairs=len(ls),near=nnear,near_after_fp16=nhalf,numeric_identical=neq,same_bits_native=bits,min_rel_adi=min(dist),max_cos=max(float(r['cos']) for r in ls if r['cos']))
    rows('reuse_checks.tsv',checks())
    assert all(x['tensor']=='model.encoder.embed_positions.weight' for x in read('near_tensors.tsv') if x['candidate']!='CT')
    with (out/'joint_tensors.tsv').open() as f:
        c=Counter((x['left'],x['right']) for x in csv.DictReader(f,delimiter='\t'))
    assert len(c)==78 and set(c.values())=={1259}
    nearest=read('nearest.tsv')
    assert Counter(x['nearer'] for x in nearest if '.layers.' in x['group'])=={'V2':46,'XA':18}
    for r in nearest:
        if r['group']=='all':
            assert r['nearer']=='XA'
            for a,b in [('AX_rel_adi','rel_adi'),('XA_vs_V2','candidate_vs_v2'),('delta_cos','cos')]:
                assert math.isclose(float(r[a]),float(bytag['XA'][b]),rel_tol=1e-11)
        if r['group'] in ('without_tokens','blocks','encoder32','decoder32'):assert r['nearer']=='V2'
    fits=read('joint_fit.tsv')
    for r in fits:
        if r['scope']=='all' and ',' not in r['columns']:
            assert math.isclose(float(r['explained']),float(bytag[r['columns']]['cos'])**2,abs_tol=1e-12)
    assert len([r for r in fits if '.layers.' in r['scope'] and r['columns']=='TH,TW,B25,SH,B26,OU,XA'])==64
    orig=read('candidates_initial.tsv'); first=read('candidates.tsv');more=read('supplement.tsv')
    allrows=first+more
    assert len(orig)==len(first)==120 and len(more)==24
    assert [r['repo'] for r in first]==[r['repo'] for r in orig]
    assert {r['repo'] for r in allrows if r['compared']=='full'}=={r['repo'] for r in cache if r['tag'] in tags}
    for r in allrows:
        assert (r['compared']=='full')==(not r['reason_not_compared'])
        assert (r['in_cache']=='yes')==(r['repo'] in {c['repo'] for c in cache})
    left=read('unchecked_large_v2.tsv');queue=read('to_download.tsv')
    assert len(left)==60 and len(queue)==52
    assert {x['repo'] for x in queue}=={x['repo'] for x in left if x['gated']=='false'}
    assert len(read('gated.tsv'))==4 and first[12]['gated']=='manual'
    assert all(x['in_cache']=='no' and x['file_source'].startswith('https://huggingface.co/') for x in queue)
    assert sum(not x['weight_filenames'] for x in queue)==5
    assert sum(x['file_evidence'].startswith('CT2') for x in queue)==5
    assert sum(x['file_evidence'] in ('tree / blob','commit') for x in queue)==40
    print('PASS: 78 pairs, 98202 tensor pairs, 4992 layer pairs, 120 + 24 entries, controls, projection, fits and nearest')
if __name__=='__main__':main()
