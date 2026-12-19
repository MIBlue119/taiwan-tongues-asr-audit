"""No repository code. Inspect actual HF saves in local installations."""
from pathlib import Path
import json, sys, os, csv
import transformers as tf
from safetensors import safe_open
import torch
o=Path(__file__).resolve().parents[1]
b=next((Path('$AUDIT_WORK/hf/hub/models--openai--whisper-large-v2')/'snapshots').iterdir())
p=next((b.parents[2]/'models--adi-gov-tw--Taiwan-Tongues-ASR-CE-pretrained-v1.0'/'snapshots').iterdir())
d=o/'results'/('save_'+tf.__version__)
d.mkdir(exist_ok=True)
print(tf.__version__,torch.__version__,sys.executable,flush=True)
def read(d,f):return json.loads((d/f).read_text())
t=tf.AutoTokenizer.from_pretrained(str(b),use_fast=True)
for l in ('nan','hak','en','zh'):
    try:
        t.set_prefix_tokens(language=l,task='transcribe',predict_timestamps=False)
        print(l,type(t).__name__,t("hello").input_ids)
    except Exception as e: print(l,type(e).__name__,str(e)[:65])
t.save_pretrained(d)
a=tf.AutoFeatureExtractor.from_pretrained(str(b))
a.save_pretrained(d)
c=tf.AutoConfig.from_pretrained(str(b))
c.update(dict(forced_decoder_ids=None,suppress_tokens=None,apply_spec_augment=False))
c.name_or_path='model_for_finetune'
c.save_pretrained(d)
print('config after update',read(d,'config.json'))
print('files',sorted(x.name for x in d.iterdir()))
for f in ['tokenizer.json','tokenizer_config.json','added_tokens.json','special_tokens_map.json','normalizer.json','vocab.json','preprocessor_config.json']:
    if not (d/f).exists():continue
    x,y=read(p,f),read(d,f)
    print(f,'vs P, same_bytes=',(p/f).read_bytes()==(d/f).read_bytes(),'changed keys=',[k for k in x.keys()|y.keys() if x.get(k,'MISSING')!=y.get(k,'MISSING')][:25])
    if f=='tokenizer.json': print('template', y['post_processor']['single'])
# Tiny random architecture tests only storage and keyword handling.
tiny=tf.WhisperConfig(d_model=16,encoder_attention_heads=1,decoder_attention_heads=1,encoder_ffn_dim=32,decoder_ffn_dim=32,decoder_layers=1,encoder_layers=1)
m=tf.WhisperForConditionalGeneration(tiny)
m.save_pretrained(d/'tiny')
with safe_open(str(d/'tiny/model.safetensors'),framework='pt') as st:
    print('tied',m.proj_out.weight is m.model.decoder.embed_tokens.weight,'saved proj_out.weight', 'proj_out.weight' in st.keys())
for key in ['dtype','torch_dtype']:
    try:
        model=tf.AutoModelForSpeechSeq2Seq.from_pretrained(str(d/'tiny'),config=tiny,**{key:torch.float32})
        print(key,'OK',model.config.name_or_path)
    except Exception as e:print(key,type(e).__name__,str(e)[:125])
