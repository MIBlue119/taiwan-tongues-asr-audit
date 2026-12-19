"""Build isolated, reviewed copy of only train_asr.py and track changes. Run using audioghost."""
import subprocess as sp, sys, os, difflib, pathlib, json, hashlib, shutil
from importlib.metadata import version
from pathlib import Path
o=Path(__file__).resolve().parents[1]
r=Path('$SCRATCH/upstream')
h=Path('$AUDIT_WORK/hf/hub/models--openai--whisper-small')
rev='973afd24965f72e36ca33b3055d56a652f456b4d'
d=o/'mini'
d.mkdir(exist_ok=True)
os.chdir(d)
env=dict(os.environ,HOME=str(d),XDG_CACHE_HOME=str(d/'cache'),TMPDIR=str(d),NUMBA_CACHE_DIR=str(d/'numba'),HF_HOME=str(d/'hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='5',MKL_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
def git(*args):
    return sp.check_output(['git','-C',str(r),*args])
assert git('rev-parse','c4b2c27:train_asr.py').strip()==b'32bab5531eac5558a3edf2f8a7e5832c71689cd1'
orig=git('show','c4b2c27:train_asr.py').decode()
# Do not import local cer.py. No metrics predictions requested.
src=orig.replace('metric = evaluate.load("cer")','metric = None  # offline, loss-only eval').replace('batch["labels"] = tokenizer(input_str).input_ids','''batch["labels"] = tokenizer(input_str).input_ids
        print("PREFIX", type(batch).__name__, batch.get("lang"), sample_lang, batch["labels"][:4], len(batch["labels"])-1, flush=True)''')
(d/'mini_train.py').write_text(src)
(o/'results/mini.patch').write_text(''.join(difflib.unified_diff(orig.splitlines(True),src.splitlines(True),'HEAD/train_asr.py','mini/mini_train.py')))
if not (d/'small').exists(): (d/'small').symlink_to(h/'snapshots'/rev, target_is_directory=True)
for name in git('ls-tree','--name-only','-r','c4b2c27','sample_corpus').decode().splitlines():
    f=Path(name)
    assert f.suffix in ['.tsv','.wav'] and '..' not in f.parts and not f.is_absolute()
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_bytes(git('show','c4b2c27:'+name))
args='''--model_name_or_path=small --dataset_name=csv --corpus_data_dir=sample_corpus
--dataset_config_name=train_ds_01:zh+train_ds_02:en --language=zh --train_split_name=train+validated
--eval_split_name=test --max_steps=2 --output_dir=out --per_device_train_batch_size=1
--gradient_accumulation_steps=1 --per_device_eval_batch_size=1 --logging_steps=1 --learning_rate=1e-5
--warmup_steps=1 --eval_strategy=steps --eval_steps=2 --save_strategy=steps --save_steps=2
--generation_max_length=225 --length_column_name=input_length
--max_duration_in_seconds=30 --text_column_name=sentence --freeze_feature_encoder=False
--gradient_checkpointing --sortish_sampler=True --streaming=False --do_train --do_eval
--use_cpu --report_to=none --disable_tqdm=True'''.split()
print('small',rev,flush=True)
print({p:version(p) for p in ['torch','transformers','datasets','evaluate','accelerate','tokenizers']},flush=True)
print(*args,flush=True)
sp.run([sys.executable,'-sB','mini_train.py',*args],check=True,env=env)
with (o/'results/mini_files.tsv').open('w') as out:
    for f in sorted(Path('out').rglob('*')):
        if not f.is_file():continue
        print(f,f.stat().st_size,sep='\t',file=out)
        if f.name=='model.safetensors':
            with f.open('rb') as fp: data=json.loads(fp.read(int.from_bytes(fp.read(8),'little')))
            print(str(f)+'#header', str((len(data)-1, data.get('__metadata__'),data.get('proj_out.weight'),data['model.decoder.embed_tokens.weight'])),sep='\t',file=out)
        if f.parent==Path('out') and f.name in ('config.json','preprocessor_config.json','generation_config.json','README.md','trainer_state.json'):
            shutil.copyfile(f,o/'results'/('mini_'+f.name))
