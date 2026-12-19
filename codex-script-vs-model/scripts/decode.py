"""CPU probe. Never extract archive paths or apply transcript normalization."""
import io, tarfile, hashlib, csv, sys
from pathlib import Path
import faster_whisper as fw
import ctranslate2
hub = Path('$AUDIT_WORK/hf/hub')
def snap(d):
    return d/'snapshots'/(d/'refs/main').read_text().strip()
ct=snap(hub/'models--adi-gov-tw--Taiwan-Tongues-ASR-CE-v1.0')
print(f'# faster-whisper={fw.__version__} ctranslate2={ctranslate2.__version__} ct={ct.name} cpu int8 beam=1 temp=0 without_timestamps=True vad=False condition_on_previous_text=False',flush=True)
model=fw.WhisperModel(str(ct),device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
w.writerow(['sample','revision','tar_member','sha256','ref','language','raw_text'])
for ds in ['en','zhtw','hokkien','hakka']:
    d=snap(hub/f'datasets--adi-gov-tw--Taiwan-Tongues-ASR-CE-dataset-{ds}-sample')
    with tarfile.open(d/'test/test-000000.tar','r|') as tf:
        for f in tf:
            if f.name.endswith(('.mp3','.wav')):
                audio=tf.extractfile(f).read()
                name=f.name
            if f.name.endswith('.txt'):
                assert name.split('.')[0]==f.name.split('.')[0]
                ref=tf.extractfile(f).read().decode().strip()
                for lang in (['zh','en'] if ds=='en' else ['zh']):
                    seg,_=model.transcribe(io.BytesIO(audio),language=lang,task='transcribe',beam_size=1,temperature=0.0,condition_on_previous_text=False,without_timestamps=True,vad_filter=False)
                    w.writerow([ds,d.name,name,hashlib.sha256(audio).hexdigest(),ref,lang,''.join(x.text for x in seg)])
                    sys.stdout.flush()
                if name.startswith('test-000000001'): break
