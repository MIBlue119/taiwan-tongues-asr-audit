"""Check model save fields with a tiny local Whisper built from the base config. Do not train."""
from pathlib import Path
import transformers as tf, torch, json, os, shutil, tempfile
from safetensors import safe_open
o=Path(__file__).resolve().parents[1]
b=next(Path('$AUDIT_WORK/hf/hub/models--openai--whisper-large-v2/snapshots').iterdir())
dest=o/'results'/('save_'+tf.__version__)
dest.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=o) as tmp:
    os.chdir(tmp)
    src=Path('model_for_finetune')
    c=tf.AutoConfig.from_pretrained(str(b))
    c.update(dict(d_model=16,encoder_attention_heads=1,decoder_attention_heads=1,encoder_ffn_dim=32,decoder_ffn_dim=32,decoder_layers=1,encoder_layers=1,num_hidden_layers=1))
    m=tf.WhisperForConditionalGeneration(c)
    m.save_pretrained(src)
    shutil.copyfile(b/'generation_config.json',src/'generation_config.json')
    x=json.loads((b/'config.json').read_text())
    for k in ['d_model','encoder_attention_heads','decoder_attention_heads','encoder_ffn_dim','decoder_ffn_dim','decoder_layers','encoder_layers','num_hidden_layers']:
        x[k]=getattr(c,k)
    (src/'config.json').write_text(json.dumps(x))
    c=tf.AutoConfig.from_pretrained(str(src))
    c.update(dict(forced_decoder_ids=None,suppress_tokens=None,apply_spec_augment=False))
    kw={'dtype':torch.float32} if tf.__version__.startswith('5.') else {}
    m=tf.AutoModelForSpeechSeq2Seq.from_pretrained(str(src),config=c,**kw)
    m.config.use_cache=False
    m.save_pretrained('target')
    for f in ('config.json','generation_config.json'):
        shutil.copyfile(Path('target')/f,dest/('model_'+f))
    with safe_open('target/model.safetensors',framework='pt') as st:
        print('tied',m.proj_out.weight is m.model.decoder.embed_tokens.weight,'saved proj_out.weight', 'proj_out.weight' in st.keys())
    os.chdir(o)
