"""Parse only the Trainer options found by reading launchers, no command execution."""
import ast,re,subprocess as sp,transformers as tf,sys
from pathlib import Path
r='$SCRATCH/upstream'
def read(commit,f):
    return sp.check_output(['git','-C',r,'show',commit+':'+f],text=True)
print(sys.executable,tf.__version__)
parser=tf.HfArgumentParser(tf.Seq2SeqTrainingArguments)
for rev in ['506bc68','0c28344','294334c','0429c1e','c4b2c27']:
    nodes=ast.parse(read(rev,'train_asr.py')).body
    custom={i.target.id for cls in nodes if isinstance(cls,ast.ClassDef) and cls.name in ('ModelArguments','DataTrainingArguments') for i in cls.body if isinstance(i,ast.AnnAssign)}
    for launcher in (['run.sh'] if rev=='506bc68' else ['train.sh','train.bat']):
        flags=re.findall(r'^\s*(--[a-z_0-9]+(?:=\S+)?)',read(rev,launcher),re.M)
        opts=[a.replace('"','') for a in flags if a.split('=')[0][2:] not in custom]
        values,rem=parser.parse_known_args(opts)
        print(rev,launcher,len(flags),len(opts), 'remaining',rem,'trainer',*opts)
