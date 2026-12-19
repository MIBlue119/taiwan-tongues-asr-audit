from pathlib import Path
import os, csv
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.getenv('OUT',ROOT/'results'))
HUB=Path(os.environ['HUB'])
UP=Path(os.environ.get('UP','$SCRATCH/upstream'))
pins={k:(repo,rev) for k,repo,rev in csv.reader(open(ROOT/'scripts/pins.tsv'),delimiter='\t')}
def path(k):
    repo,rev=pins[k]
    return HUB/('models--'+repo.replace('/','--'))/'snapshots'/rev
def save(file,rows):
    rows=list(rows)
    with open(OUT/(file+'.tsv'),'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(file):
    with open(OUT/(file+'.tsv')) as f: return list(csv.DictReader(f,delimiter='\t'))
models=['HF','TH','TW','SH','B25','B26']
langs=['zhtw','en','hokkien','hakka']
