"""Shared helpers for Whisper weight-lineage forensics.

Loaders never execute code from downloaded repos:
  * safetensors is parsed directly (header JSON + raw buffers),
  * PyTorch pickles are opened with torch.load(weights_only=True),
  * CTranslate2 model.bin is parsed with a small pure-Python reader.

All tensors are exposed under the Hugging Face `WhisperForConditionalGeneration`
names with the leading "model." stripped (e.g. "encoder.layers.0.fc1.weight").
"""
import json
import os
import struct

import numpy as np

HF_HOME = os.environ.get("HF_HOME")  # honoured by huggingface_hub as well

ST_DTYPES = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "I32": np.int32,
             "BF16": None}


def bf16_to_f32(raw_u16):
    """Decode bfloat16 raw uint16 words to float32 (exact)."""
    return (np.asarray(raw_u16).astype(np.uint32) << 16).view(np.float32)


def resolve(repo_or_path, filename=None, revision=None):
    """Return a local path for `repo_or_path` (a local file/dir or an HF repo id)."""
    if os.path.exists(repo_or_path):
        return os.path.join(repo_or_path, filename) if filename and os.path.isdir(repo_or_path) else repo_or_path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_or_path, filename, revision=revision)


def norm_name(name):
    """Normalise HF key names (strip 'model.' prefix)."""
    return name[6:] if name.startswith("model.") else name


class SafetensorsFile:
    """Minimal lazy safetensors reader backed by np.memmap."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.meta = self.header.pop("__metadata__", None)
        self.names = {norm_name(k): k for k in self.header}

    def keys(self):
        return list(self.names)

    def info(self, name):
        return self.header[self.names[name]]

    def get(self, name):
        h = self.info(name)
        s, e = h["data_offsets"]
        if h["dtype"] == "BF16":  # bfloat16 = upper 16 bits of an IEEE float32
            raw = np.memmap(self.path, dtype=np.uint16, mode="r", offset=self.base + s, shape=tuple(h["shape"]))
            return bf16_to_f32(raw)
        dt = ST_DTYPES[h["dtype"]]
        arr = np.memmap(self.path, dtype=dt, mode="r", offset=self.base + s, shape=tuple(h["shape"]))
        return arr


class TorchBinFile:
    """PyTorch checkpoint (.bin) loaded with weights_only=True (no arbitrary code)."""

    def __init__(self, path):
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "state_dict" in sd and not hasattr(sd["state_dict"], "shape"):
            sd = sd["state_dict"]
        self.sd = {norm_name(k): v for k, v in sd.items() if hasattr(v, "shape")}

    def keys(self):
        return list(self.sd)

    def get(self, name):
        return self.sd[name].numpy()


CT2_TYPES = [np.float32, np.int8, np.int16, np.int32, np.float16, None]


def read_ct2(path):
    """Parse a CTranslate2 model.bin -> (variables dict name -> np.memmap, aliases dict, spec, revision)."""
    variables, aliases = {}, {}
    with open(path, "rb") as f:
        def rs():
            n = struct.unpack("<H", f.read(2))[0]
            return f.read(n)[:-1].decode()
        version = struct.unpack("<I", f.read(4))[0]
        spec = rs() if version >= 2 else ""
        rev = struct.unpack("<I", f.read(4))[0] if version >= 2 else 0
        nvar = struct.unpack("<I", f.read(4))[0]
        for _ in range(nvar):
            name = rs()
            rank = struct.unpack("<B", f.read(1))[0]
            dims = struct.unpack("<%dI" % rank, f.read(4 * rank))
            if version >= 4:
                tid = struct.unpack("<B", f.read(1))[0]
                nbytes = struct.unpack("<I", f.read(4))[0]
                dt = CT2_TYPES[tid]
            else:
                isz = struct.unpack("<B", f.read(1))[0]
                nitems = struct.unpack("<I", f.read(4))[0]
                nbytes = isz * nitems
                dt = {4: np.float32, 2: np.int16, 1: np.int8}[isz]
            off = f.tell()
            if dt is not None:
                variables[name] = np.memmap(path, dtype=dt, mode="r", offset=off, shape=tuple(dims))
            f.seek(off + nbytes)
        if version >= 3:
            nal = struct.unpack("<I", f.read(4))[0]
            for _ in range(nal):
                a = rs(); aliases[a] = rs()
    return variables, aliases, spec, rev, version


class CT2Whisper:
    """Expose a CTranslate2 Whisper model.bin under HF tensor names.

    CT2 packs q/k/v projections of self-attention into one linear (linear_0), and k/v of
    cross-attention into linear_1; Whisper's k_proj has no bias (CT2 stores zeros).
    """

    def __init__(self, path):
        self.path = path
        self.vars, self.aliases, self.spec, self.rev, self.version = read_ct2(path)
        self.map = {}
        self._build()

    def _v(self, name):
        name = self.aliases.get(name, name)
        return self.vars[name]

    def _has(self, name):
        return name in self.vars or name in self.aliases

    def _build(self):
        m = self.map
        d = None
        for side, n_layers_guess in (("encoder", 64), ("decoder", 64)):
            if side == "encoder":
                for c in ("conv1", "conv2"):
                    m[f"encoder.{c}.weight"] = (f"encoder/{c}/weight", None)
                    m[f"encoder.{c}.bias"] = (f"encoder/{c}/bias", None)
                m["encoder.embed_positions.weight"] = ("encoder/position_encodings/encodings", None)
            else:
                m["decoder.embed_tokens.weight"] = ("decoder/embeddings/weight", None)
                m["decoder.embed_positions.weight"] = ("decoder/position_encodings/encodings", None)
                m["proj_out.weight"] = ("decoder/projection/weight", None)
            m[f"{side}.layer_norm.weight"] = (f"{side}/layer_norm/gamma", None)
            m[f"{side}.layer_norm.bias"] = (f"{side}/layer_norm/beta", None)
            for i in range(n_layers_guess):
                p = f"{side}/layer_{i}"
                if not self._has(f"{p}/self_attention/linear_0/weight"):
                    break
                h = f"{side}.layers.{i}"
                if d is None:
                    d = self._v(f"{p}/self_attention/linear_0/weight").shape[1]
                sa = f"{p}/self_attention"
                for j, q in enumerate(("q_proj", "k_proj", "v_proj")):
                    m[f"{h}.self_attn.{q}.weight"] = (f"{sa}/linear_0/weight", (j * d, (j + 1) * d))
                    if q != "k_proj":
                        m[f"{h}.self_attn.{q}.bias"] = (f"{sa}/linear_0/bias", (j * d, (j + 1) * d))
                m[f"{h}.self_attn.out_proj.weight"] = (f"{sa}/linear_1/weight", None)
                m[f"{h}.self_attn.out_proj.bias"] = (f"{sa}/linear_1/bias", None)
                m[f"{h}.self_attn_layer_norm.weight"] = (f"{sa}/layer_norm/gamma", None)
                m[f"{h}.self_attn_layer_norm.bias"] = (f"{sa}/layer_norm/beta", None)
                if side == "decoder":
                    ca = f"{p}/attention"
                    m[f"{h}.encoder_attn.q_proj.weight"] = (f"{ca}/linear_0/weight", None)
                    m[f"{h}.encoder_attn.q_proj.bias"] = (f"{ca}/linear_0/bias", None)
                    m[f"{h}.encoder_attn.k_proj.weight"] = (f"{ca}/linear_1/weight", (0, d))
                    m[f"{h}.encoder_attn.v_proj.weight"] = (f"{ca}/linear_1/weight", (d, 2 * d))
                    m[f"{h}.encoder_attn.v_proj.bias"] = (f"{ca}/linear_1/bias", (d, 2 * d))
                    m[f"{h}.encoder_attn.out_proj.weight"] = (f"{ca}/linear_2/weight", None)
                    m[f"{h}.encoder_attn.out_proj.bias"] = (f"{ca}/linear_2/bias", None)
                    m[f"{h}.encoder_attn_layer_norm.weight"] = (f"{ca}/layer_norm/gamma", None)
                    m[f"{h}.encoder_attn_layer_norm.bias"] = (f"{ca}/layer_norm/beta", None)
                ff = f"{p}/ffn"
                m[f"{h}.fc1.weight"] = (f"{ff}/linear_0/weight", None)
                m[f"{h}.fc1.bias"] = (f"{ff}/linear_0/bias", None)
                m[f"{h}.fc2.weight"] = (f"{ff}/linear_1/weight", None)
                m[f"{h}.fc2.bias"] = (f"{ff}/linear_1/bias", None)
                m[f"{h}.final_layer_norm.weight"] = (f"{ff}/layer_norm/gamma", None)
                m[f"{h}.final_layer_norm.bias"] = (f"{ff}/layer_norm/beta", None)
        self.map = {k: v for k, v in m.items() if self._has(v[0])}

    def keys(self):
        return list(self.map)

    def get(self, name):
        src, sl = self.map[name]
        a = self._v(src)
        return a if sl is None else a[sl[0]:sl[1]]


class MultiFile:
    """Union of several shard readers (e.g. model-00001-of-00002.safetensors)."""

    def __init__(self, parts):
        self.parts = parts
        self.where = {k: p for p in parts for k in p.keys()}

    def keys(self):
        return list(self.where)

    def get(self, name):
        return self.where[name].get(name)


def _shards(files):
    return sorted(f for f in files if f.startswith("model-") and f.endswith(".safetensors") and "/" not in f)


def open_model(repo_or_path, revision=None):
    """Open a checkpoint: local file, local dir, or HF repo id. Picks safetensors > .bin(pytorch) > CT2."""
    p = repo_or_path
    if os.path.isdir(p):
        sh = _shards(os.listdir(p))
        if sh and not os.path.exists(os.path.join(p, "model.safetensors")):
            return MultiFile([SafetensorsFile(os.path.join(p, f)) for f in sh])
        for fn in ("model.safetensors", "pytorch_model.bin", "model.bin"):
            if os.path.exists(os.path.join(p, fn)):
                p = os.path.join(p, fn); break
    elif not os.path.exists(p):
        from huggingface_hub import list_repo_files
        files = set(list_repo_files(repo_or_path, revision=revision))
        sh = _shards(files)
        if sh and "model.safetensors" not in files:
            return MultiFile([SafetensorsFile(resolve(repo_or_path, f, revision)) for f in sh])
        for fn in ("model.safetensors", "pytorch_model.bin", "model.bin"):
            if fn in files:
                p = resolve(repo_or_path, fn, revision); break
        else:
            raise FileNotFoundError(f"no known weight file in {repo_or_path}: {sorted(files)}")
    if p.endswith(".safetensors"):
        return SafetensorsFile(p)
    with open(p, "rb") as f:
        magic = f.read(4)
    if magic[:2] == b"PK" or magic[:1] == b"\x80":
        return TorchBinFile(p)
    return CT2Whisper(p)


def group_of(name):
    if name.startswith("encoder.conv") or name == "encoder.embed_positions.weight":
        return "enc_frontend"
    if name.startswith("encoder."):
        return "encoder"
    if name in ("decoder.embed_tokens.weight", "proj_out.weight"):
        return "tok_embed"
    if name == "decoder.embed_positions.weight":
        return "dec_pos_embed"
    if name.startswith("decoder."):
        return "decoder"
    return "other"


def f64(a, as_fp16=False):
    """Materialise as float64; optionally round through float16 first (to match an fp16 checkpoint)."""
    a = np.asarray(a)
    if as_fp16 and a.dtype != np.float16:
        a = a.astype(np.float16)
    return a.astype(np.float64).ravel()
