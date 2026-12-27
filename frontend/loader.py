from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
import numpy as np

from .ir import LayerIR, ModelIR, TensorIR, TransformerBlockIR

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[np.dtype, int]] = {
    "F64": (np.dtype("<f8"), 8),
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "BOOL": (np.dtype("?"), 1),
}

_EMBED_KEYS = (
    "embed_tokens",
    "embed_tokens.weight",
    "model.embed_tokens.weight",
    "tok_embeddings.weight",
    "transformer.wte.weight",
)

_LM_HEAD_KEYS = (
    "lm_head",
    "lm_head.weight",
    "output.weight",
)

_FINAL_NORM_KEYS = (
    "model.norm.weight",
    "norm.weight",
    "transformer.ln_f.weight",
    "final_layernorm.weight",
)


def _bf16_bytes_to_fp32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def load_safetensors_file(file_path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    """
    .safetensors dosyasını yükler. safetensors kütüphanesi kuruluysa onu kullanır;
    kurulu değilse veya NumPy'da desteklenmeyen BF16 gibi bir veri tipiyle
    karşılaşırsa açık Safetensors ikili şartnamesine birebir uyan saf NumPy
    okuyucusuna (BF16 -> FP32 dönüşümlü) otomatik geçiş yapar.
    """
    path = Path(file_path)
    try:
        from safetensors.numpy import load_file as _st_load_file  # type: ignore

        return _st_load_file(str(path))
    except ImportError:
        pass
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, IsADirectoryError, PermissionError)):
            raise
        if isinstance(exc, TypeError) or "bfloat16" in str(exc).lower():
            pass
        else:
            raise

    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Geçersiz safetensors dosyası (başlık uzunluğu okunamadı): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Geçersiz safetensors başlığı: {path}")
        header = json.loads(header_raw.decode("utf-8"))
        data_offset_base = 8 + header_len
        payload = f.read()

    tensors: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        chunk = payload[start:end]

        if dtype_str == "BF16":
            arr = _bf16_bytes_to_fp32(chunk, shape)
        elif dtype_str in _SAFETENSORS_DTYPE_MAP:
            np_dtype, _ = _SAFETENSORS_DTYPE_MAP[dtype_str]
            arr = np.frombuffer(chunk, dtype=np_dtype).reshape(shape).copy()
        else:
            raise ValueError(f"Desteklenmeyen safetensors veri tipi '{dtype_str}' (tensör: {name})")

        tensors[name] = arr

    _ = data_offset_base
    return tensors


def save_safetensors_file(tensors: dict[str, np.ndarray], file_path: str | os.PathLike[str]) -> None:
    """
    NumPy tensör sözlüğünü geçerli .safetensors biçiminde diske yazar.
    """
    path = Path(file_path)
    try:
        from safetensors.numpy import save_file as _st_save_file  # type: ignore

        _st_save_file(tensors, str(path))
        return
    except ImportError:
        pass

    dtype_inv = {
        np.dtype("float64"): "F64",
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("int64"): "I64",
        np.dtype("int32"): "I32",
        np.dtype("int16"): "I16",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
        np.dtype("bool"): "BOOL",
    }

    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0

    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr)
        dt_key = np.dtype(arr_c.dtype.name)
        if dt_key not in dtype_inv:
            raise ValueError(f"Safetensors kaydı için desteklenmeyen dtype: {arr_c.dtype}")
        raw = arr_c.astype(arr_c.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": dtype_inv[dt_key],
            "shape": list(arr_c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


# ---------------------------------------------------------------------------
# Saf Python ONNX Protobuf Okuyucusu (onnx kurulu değilse devreye girer)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Eksik protobuf varint verisi.")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7


def _iter_protobuf_fields(buf: bytes):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Desteklenmeyen protobuf wire_type: {wire_type}")


_ONNX_DTYPE_MAP: dict[int, np.dtype] = {
    1: np.dtype("<f4"),   # FLOAT
    2: np.dtype("<u1"),   # UINT8
    3: np.dtype("<i1"),   # INT8
    5: np.dtype("<i2"),   # INT16
    6: np.dtype("<i4"),   # INT32
    7: np.dtype("<i8"),   # INT64
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
}


def _parse_onnx_tensor_proto(buf: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data = b""
    float_data: list[float] = []
    int32_data: list[int] = []
    int64_data: list[int] = []
    double_data: list[float] = []

    for field_num, wire_type, val in _iter_protobuf_fields(buf):
        if field_num == 1:  # dims
            if wire_type == 0:
                dims.append(int(val))
            elif wire_type == 2:
                p = 0
                while p < len(val):
                    d, p = _read_varint(val, p)
                    dims.append(int(d))
        elif field_num == 2 and wire_type == 0:  # data_type
            data_type = int(val)
        elif field_num == 4:  # float_data
            if wire_type == 5:
                float_data.append(struct.unpack("<f", val)[0])
            elif wire_type == 2:
                float_data.extend(np.frombuffer(val, dtype="<f4").tolist())
        elif field_num == 5:  # int32_data
            if wire_type == 0:
                int32_data.append(int(val))
            elif wire_type == 2:
                p = 0
                while p < len(val):
                    v, p = _read_varint(val, p)
                    int32_data.append(int(v))
        elif field_num == 7:  # int64_data
            if wire_type == 0:
                int64_data.append(int(val))
            elif wire_type == 2:
                p = 0
                while p < len(val):
                    v, p = _read_varint(val, p)
                    int64_data.append(int(v))
        elif field_num == 8 and wire_type == 2:  # name
            name = val.decode("utf-8")
        elif field_num == 9 and wire_type == 2:  # raw_data
            raw_data = val
        elif field_num == 10:  # double_data
            if wire_type == 1:
                double_data.append(struct.unpack("<d", val)[0])
            elif wire_type == 2:
                double_data.extend(np.frombuffer(val, dtype="<f8").tolist())

    shape = tuple(dims)
    if raw_data:
        if data_type == 16:  # BFLOAT16
            arr = _bf16_bytes_to_fp32(raw_data, shape)
        elif data_type in _ONNX_DTYPE_MAP:
            arr = np.frombuffer(raw_data, dtype=_ONNX_DTYPE_MAP[data_type]).reshape(shape).copy()
        else:
            raise ValueError(f"Desteklenmeyen ONNX TensorProto data_type: {data_type}")
    elif float_data:
        arr = np.array(float_data, dtype=np.float32).reshape(shape)
    elif double_data:
        arr = np.array(double_data, dtype=np.float64).reshape(shape)
    elif int32_data:
        arr = np.array(int32_data, dtype=np.int32).reshape(shape)
    elif int64_data:
        arr = np.array(int64_data, dtype=np.int64).reshape(shape)
    else:
        arr = np.zeros(shape, dtype=np.float32)

    return name, arr


def _parse_onnx_node_proto(buf: bytes) -> dict:
    inputs: list[str] = []
    outputs: list[str] = []
    op_type = ""
    trans_b = 0
    for field_num, wire_type, val in _iter_protobuf_fields(buf):
        if field_num == 1 and wire_type == 2:
            inputs.append(val.decode("utf-8"))
        elif field_num == 2 and wire_type == 2:
            outputs.append(val.decode("utf-8"))
        elif field_num == 4 and wire_type == 2:
            op_type = val.decode("utf-8")
        elif field_num == 5 and wire_type == 2:  # AttributeProto
            attr_name = ""
            attr_i = 0
            for af, aw, av in _iter_protobuf_fields(val):
                if af == 1 and aw == 2:
                    attr_name = av.decode("utf-8")
                elif af == 3 and aw == 0:
                    attr_i = int(av)
            if attr_name == "transB":
                trans_b = attr_i
    return {"op_type": op_type, "inputs": inputs, "outputs": outputs, "transB": trans_b}


def _load_onnx_raw(file_path: Path) -> tuple[dict[str, np.ndarray], list[dict]]:
    try:
        import onnx  # type: ignore
        from onnx import numpy_helper  # type: ignore

        model = onnx.load(str(file_path))
        initializers = {
            init.name: numpy_helper.to_array(init).copy()
            for init in model.graph.initializer
        }
        nodes = []
        for node in model.graph.node:
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            nodes.append(
                {
                    "op_type": node.op_type,
                    "inputs": list(node.input),
                    "outputs": list(node.output),
                    "transB": trans_b,
                }
            )
        return initializers, nodes
    except ImportError:
        pass

    raw = file_path.read_bytes()
    graph_bytes = b""
    for field_num, wire_type, val in _iter_protobuf_fields(raw):
        if field_num == 7 and wire_type == 2:  # ModelProto.graph
            graph_bytes = val
            break
    if not graph_bytes:
        raise ValueError(f"ONNX dosyasında GraphProto bulunamadı: {file_path}")

    initializers: dict[str, np.ndarray] = {}
    nodes: list[dict] = []
    for field_num, wire_type, val in _iter_protobuf_fields(graph_bytes):
        if field_num == 1 and wire_type == 2:  # GraphProto.node
            nodes.append(_parse_onnx_node_proto(val))
        elif field_num == 5 and wire_type == 2:  # GraphProto.initializer
            t_name, t_arr = _parse_onnx_tensor_proto(val)
            initializers[t_name] = t_arr

    return initializers, nodes


# ---------------------------------------------------------------------------
# Sözlük Budama (Vocabulary Pruning) ve ModelIR İnşası
# ---------------------------------------------------------------------------

def prune_vocabulary_tensor(
    arr: np.ndarray,
    max_vocab: int | None,
    keep_token_ids: list[int] | None = None,
    vocab_axis: int = 0,
) -> tuple[np.ndarray, int]:
    """
    Embedding veya LM-head tensörünü max_vocab satırına/sütununa budar.
    max_vocab <= 0 veya None ise budama yapılmaz.
    Dönüş: (budanmış_tensör, orijinal_sözlük_boyutu)
    """
    orig_vocab = int(arr.shape[vocab_axis])
    limit = orig_vocab if (max_vocab is None or max_vocab <= 0) else int(max_vocab)
    if keep_token_ids is not None:
        valid_ids = [idx for idx in keep_token_ids if 0 <= idx < orig_vocab][:limit]
        if not valid_ids:
            raise ValueError("keep_token_ids geçerli token indeksi içermiyor.")
        pruned = np.take(arr, valid_ids, axis=vocab_axis).copy()
        return pruned, orig_vocab

    if orig_vocab <= limit:
        return arr.copy(), orig_vocab

    if vocab_axis == 0:
        return arr[:limit].copy(), orig_vocab
    return arr[:, :limit].copy(), orig_vocab


_SUBLAYER_ORDER = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "w1",
    "w3",
    "w2",
    "fc1",
    "fc2",
)


def _natural_sort_key(text: str):
    lower = text.lower()
    sub_rank = len(_SUBLAYER_ORDER)
    for idx, token in enumerate(_SUBLAYER_ORDER):
        if token in lower:
            sub_rank = idx
            break
    # Katman numarası varsa önce katman numarasına, sonra ileri geçiş (forward) alt-katman sırasına göre diz
    nums = [int(m) for m in re.findall(r"\d+", text)]
    prefix = re.sub(r"\d+.*$", "", text)
    return (prefix, nums[0] if nums else -1, sub_rank, [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)])


def _extract_special_tensor(
    tensors: dict[str, np.ndarray],
    candidate_keys: tuple[str, ...],
) -> tuple[str | None, np.ndarray | None]:
    for key in candidate_keys:
        if key in tensors:
            return key, tensors[key]
    for key in tensors:
        lower = key.lower()
        for cand in candidate_keys:
            if lower.endswith(cand):
                return key, tensors[key]
    return None, None


def _detect_transformer_blocks(
    layers_ir: list[LayerIR],
    tensors: dict[str, np.ndarray],
) -> list[TransformerBlockIR]:
    """
    Llama / Qwen2 / SmolLM2 / Mistral tarzı decoder bloklarını (q/k/v/o/gate/up/down + RMSNorm)
    katman adlarından otomatik tespit eder.
    """
    role_aliases = {
        "q_proj": "q_proj",
        "wq": "q_proj",
        "k_proj": "k_proj",
        "wk": "k_proj",
        "v_proj": "v_proj",
        "wv": "v_proj",
        "o_proj": "o_proj",
        "wo": "o_proj",
        "gate_proj": "gate_proj",
        "w1": "gate_proj",
        "up_proj": "up_proj",
        "w3": "up_proj",
        "down_proj": "down_proj",
        "w2": "down_proj",
    }
    block_map: dict[int, dict[str, int]] = {}
    block_prefixes: dict[int, str] = {}

    for layer in layers_ir:
        name = layer.weight.name
        m = re.search(r"((?:model\.)?layers\.(\d+))\.", name)
        if not m:
            continue
        prefix = m.group(1)
        blk_id = int(m.group(2))
        lower = name.lower()
        matched_role = None
        for alias, role in role_aliases.items():
            if f".{alias}." in lower or lower.endswith(f".{alias}"):
                matched_role = role
                break
        if matched_role is None:
            continue
        block_map.setdefault(blk_id, {})[matched_role] = int(layer.layer_id)
        block_prefixes[blk_id] = prefix

    required = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    blocks: list[TransformerBlockIR] = []
    for blk_id in sorted(block_map.keys()):
        roles = block_map[blk_id]
        if not all(r in roles for r in required):
            continue
        prefix = block_prefixes[blk_id]
        in_norm = None
        for cand in (
            f"{prefix}.input_layernorm.weight",
            f"{prefix}.attention_norm.weight",
            f"{prefix}.ln_1.weight",
        ):
            if cand in tensors and tensors[cand].ndim == 1:
                in_norm = TensorIR(name=cand, data=np.asarray(tensors[cand], dtype=np.float32), scale=1.0, dtype="fp32")
                break
        post_norm = None
        for cand in (
            f"{prefix}.post_attention_layernorm.weight",
            f"{prefix}.ffn_norm.weight",
            f"{prefix}.ln_2.weight",
        ):
            if cand in tensors and tensors[cand].ndim == 1:
                post_norm = TensorIR(name=cand, data=np.asarray(tensors[cand], dtype=np.float32), scale=1.0, dtype="fp32")
                break
        blocks.append(
            TransformerBlockIR(
                block_id=len(blocks),
                q_proj=roles["q_proj"],
                k_proj=roles["k_proj"],
                v_proj=roles["v_proj"],
                o_proj=roles["o_proj"],
                gate_proj=roles["gate_proj"],
                up_proj=roles["up_proj"],
                down_proj=roles["down_proj"],
                input_layernorm=in_norm,
                post_attention_layernorm=post_norm,
            )
        )
    return blocks


def _build_ir_from_tensors(
    tensors: dict[str, np.ndarray],
    config: dict | None,
    max_vocab: int | None,
    keep_token_ids: list[int] | None,
    default_arch: str = "nodus_model",
    weight_order: list[tuple[str, str | None, bool]] | None = None,
) -> ModelIR:
    """
    Tensör sözlüğünden ve isteğe bağlı config'den standartlaştırılmış ModelIR oluşturur.
    weight_order: [(weight_name, bias_name_or_None, transpose_to_out_in), ...]
    """
    cfg = config or {}
    embed_key, embed_arr = _extract_special_tensor(tensors, _EMBED_KEYS)
    lm_key, lm_arr = _extract_special_tensor(tensors, _LM_HEAD_KEYS)

    original_vocab = int(cfg.get("vocab_size", 0))
    embed_ir: TensorIR | None = None
    lm_ir: TensorIR | None = None

    if embed_arr is not None and embed_arr.ndim == 2:
        pruned_emb, orig_v = prune_vocabulary_tensor(
            embed_arr.astype(np.float32, copy=False),
            max_vocab=max_vocab,
            keep_token_ids=keep_token_ids,
            vocab_axis=0,
        )
        original_vocab = max(original_vocab, orig_v)
        embed_ir = TensorIR(name=embed_key or "embed_tokens", data=pruned_emb, scale=1.0, dtype="fp32")

    if lm_arr is not None and lm_arr.ndim == 2:
        # lm_head genelde (vocab, dim) şeklindedir; gerekirse (dim, vocab) eksenini tespit et
        vocab_axis = 0
        if embed_arr is not None and lm_arr.shape[1] == embed_arr.shape[0] and lm_arr.shape[0] != embed_arr.shape[0]:
            vocab_axis = 1
        pruned_lm, orig_v = prune_vocabulary_tensor(
            lm_arr.astype(np.float32, copy=False),
            max_vocab=max_vocab,
            keep_token_ids=keep_token_ids,
            vocab_axis=vocab_axis,
        )
        original_vocab = max(original_vocab, orig_v)
        if vocab_axis == 1:
            pruned_lm = pruned_lm.T.copy()
        lm_ir = TensorIR(name=lm_key or "lm_head", data=pruned_lm, scale=1.0, dtype="fp32")

    layers_ir: list[LayerIR] = []
    if weight_order is not None:
        layer_specs = weight_order
    else:
        skip_keys = {k for k in (embed_key, lm_key) if k is not None}
        linear_names = [
            k
            for k, arr in tensors.items()
            if k not in skip_keys and arr.ndim == 2
        ]
        linear_names.sort(key=_natural_sort_key)
        layer_specs = []
        for w_name in linear_names:
            b_candidate = w_name[:-7] + ".bias" if w_name.endswith(".weight") else f"{w_name}.bias"
            b_name = b_candidate if b_candidate in tensors and tensors[b_candidate].ndim == 1 else None
            layer_specs.append((w_name, b_name, False))

    for idx, (w_name, b_name, do_transpose) in enumerate(layer_specs):
        w_data = np.asarray(tensors[w_name], dtype=np.float32)
        if do_transpose:
            w_data = w_data.T.copy()
        if w_data.ndim != 2:
            continue
        out_features, in_features = int(w_data.shape[0]), int(w_data.shape[1])
        weight_ir = TensorIR(name=w_name, data=w_data, scale=1.0, dtype="fp32")
        bias_ir = None
        if b_name is not None and b_name in tensors:
            bias_ir = TensorIR(
                name=b_name,
                data=np.asarray(tensors[b_name], dtype=np.float32),
                scale=1.0,
                dtype="fp32",
            )
        layers_ir.append(
            LayerIR(
                layer_id=idx,
                op_type="linear",
                weight=weight_ir,
                in_features=in_features,
                out_features=out_features,
                bias=bias_ir,
            )
        )

    if not layers_ir:
        raise ValueError("Modelde kuantalanabilir 2D doğrusal katman (linear layer) bulunamadı.")

    inferred_dim = layers_ir[0].in_features
    inferred_hidden = max(max(l.in_features, l.out_features) for l in layers_ir)

    dim = int(cfg.get("dim", cfg.get("hidden_size", inferred_dim)))
    hidden_dim = int(cfg.get("hidden_dim", cfg.get("intermediate_size", inferred_hidden)))
    n_heads = int(cfg.get("n_heads", cfg.get("num_attention_heads", 1)))
    seq_len = int(cfg.get("seq_len", cfg.get("max_position_embeddings", 256)))
    arch = str(cfg.get("arch", cfg.get("model_type", default_arch)))

    if embed_ir is not None:
        vocab_size = int(embed_ir.data.shape[0])
    elif lm_ir is not None:
        vocab_size = int(lm_ir.data.shape[0])
    else:
        vocab_size = min(original_vocab, max_vocab) if original_vocab > 0 else int(layers_ir[-1].out_features)

    if original_vocab == 0:
        original_vocab = vocab_size

    blocks = _detect_transformer_blocks(layers_ir, tensors)

    final_norm_ir: TensorIR | None = None
    fn_key, fn_arr = _extract_special_tensor(tensors, _FINAL_NORM_KEYS)
    if fn_arr is not None and fn_arr.ndim == 1:
        final_norm_ir = TensorIR(
            name=fn_key or "model.norm.weight",
            data=np.asarray(fn_arr, dtype=np.float32),
            scale=1.0,
            dtype="fp32",
        )

    head_dim = int(cfg.get("head_dim", dim // max(1, n_heads)))
    n_kv_heads = int(cfg.get("n_kv_heads", cfg.get("num_key_value_heads", 0)))
    if n_kv_heads <= 0:
        if blocks and head_dim > 0:
            k_layer = layers_ir[blocks[0].k_proj]
            n_kv_heads = max(1, int(k_layer.out_features) // head_dim)
        else:
            n_kv_heads = n_heads

    rms_norm_eps = float(cfg.get("rms_norm_eps", cfg.get("layer_norm_eps", 1e-6)))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings", lm_ir is None and embed_ir is not None))

    return ModelIR(
        arch=arch,
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=len(layers_ir),
        n_heads=n_heads,
        vocab_size=vocab_size,
        seq_len=seq_len,
        layers=layers_ir,
        quant_mode=1,
        original_vocab_size=original_vocab,
        embed_tokens=embed_ir,
        lm_head=lm_ir,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_word_embeddings,
        final_norm=final_norm_ir,
        blocks=blocks,
    )


def load_onnx_to_ir(
    onnx_path: str | os.PathLike[str],
    max_vocab: int = 4096,
    keep_token_ids: list[int] | None = None,
) -> ModelIR:
    """
    .onnx model dosyasından Gemm/MatMul katman ağırlıklarını (ve varsa sözlüğü) okuyup ModelIR üretir.
    """
    path = Path(onnx_path)
    initializers, nodes = _load_onnx_raw(path)

    weight_order: list[tuple[str, str | None, bool]] = []
    seen_weights: set[str] = set()

    for node in nodes:
        op = node["op_type"]
        inputs = node["inputs"]
        if op == "Gemm" and len(inputs) >= 2 and inputs[1] in initializers:
            w_name = inputs[1]
            b_name = inputs[2] if len(inputs) >= 3 and inputs[2] in initializers else None
            # Gemm: Y = A @ B^T + C (transB=1 -> B shape (out, in)), transB=0 -> B shape (in, out)
            do_transpose = node.get("transB", 0) == 0
            if w_name not in seen_weights and initializers[w_name].ndim == 2:
                weight_order.append((w_name, b_name, do_transpose))
                seen_weights.add(w_name)
        elif op == "MatMul" and len(inputs) >= 2 and inputs[1] in initializers:
            w_name = inputs[1]
            # ONNX MatMul: X (N, in) @ W (in, out) -> (out, in) için transpoze gerekir
            if w_name not in seen_weights and initializers[w_name].ndim == 2:
                weight_order.append((w_name, None, True))
                seen_weights.add(w_name)

    if not weight_order:
        weight_order = None  # Düz 2D initializer geri dönüşü

    return _build_ir_from_tensors(
        tensors=initializers,
        config=None,
        max_vocab=max_vocab,
        keep_token_ids=keep_token_ids,
        default_arch="onnx_model",
        weight_order=weight_order,
    )


def load_model_to_ir(
    model_path: str | os.PathLike[str],
    max_vocab: int = 4096,
    keep_token_ids: list[int] | None = None,
) -> ModelIR:
    """
    Model klasörünü (config.json + *.safetensors), tek .safetensors dosyasını veya
    .onnx dosyasını okuyup sözlüğü budanmış ModelIR döndürür.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model yolu bulunamadı: {path}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            return load_onnx_to_ir(path, max_vocab=max_vocab, keep_token_ids=keep_token_ids)
        if suffix == ".safetensors":
            config = None
            cfg_path = path.parent / "config.json"
            if cfg_path.is_file():
                config = json.loads(cfg_path.read_text(encoding="utf-8"))
            tensors = load_safetensors_file(path)
            return _build_ir_from_tensors(
                tensors=tensors,
                config=config,
                max_vocab=max_vocab,
                keep_token_ids=keep_token_ids,
                default_arch="safetensors_model",
            )
        raise ValueError(f"Desteklenmeyen model dosya uzantısı: {suffix} (beklenen .safetensors veya .onnx)")

    # Dizin modu
    config = None
    cfg_path = path / "config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))

    st_files = sorted(path.glob("*.safetensors"))
    if st_files:
        tensors: dict[str, np.ndarray] = {}
        for st_file in st_files:
            tensors.update(load_safetensors_file(st_file))
        return _build_ir_from_tensors(
            tensors=tensors,
            config=config,
            max_vocab=max_vocab,
            keep_token_ids=keep_token_ids,
            default_arch="safetensors_model",
        )

    onnx_files = sorted(path.glob("*.onnx"))
    if onnx_files:
        return load_onnx_to_ir(onnx_files[0], max_vocab=max_vocab, keep_token_ids=keep_token_ids)

    raise FileNotFoundError(f"Dizinde .safetensors veya .onnx modeli bulunamadı: {path}")
