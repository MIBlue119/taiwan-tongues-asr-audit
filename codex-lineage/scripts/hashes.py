"""Compute full SHA-256 in order, using bounded readahead."""
from inventory import *
import concurrent.futures as cf,time,sys
def digest(f):
    block=4<<20
    with f.open('rb') as src, cf.ThreadPoolExecutor(int(os.getenv('READERS','12'))) as pool:
        h=hashlib.sha256()
        size=f.stat().st_size
        def read(i):
            r=os.pread(src.fileno(),block,i)
            assert len(r)==min(block,size-i)
            return r
        q=collections.deque()
        for i in range(0,size,block):
            q.append(pool.submit(read,i))
            if len(q)>=24:h.update(q.popleft().result())
        for r in q:h.update(r.result())
        return h.hexdigest()
for tag in sys.argv[1:]:
    p=next(p for t,r,p in snapshots() if t==tag)
    for f in sorted(list(p.glob('model*'))+list(p.glob('pytorch_model.bin'))):
        if f.suffix not in ['.safetensors','.bin']:continue
        start=time.time()
        key=Path(os.readlink(f)).name if f.is_symlink() else ''
        hashval=digest(f)
        print(tag,f.name,hashval,key==hashval,round(time.time()-start),flush=True)
        (out/(tag+'_'+f.name+'.sha256')).write_text(hashval+'  '+f.name+'\n')
        if len(key)==64: assert key==hashval
