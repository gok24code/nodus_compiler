from dataclasses import dataclass, field
import numpy as np

@dataclass
class TensorIR:
    name: str
    data: np.ndarray
    scale: float = 1.0
    dtype: str = "fp32"  # "fp32", "int8", "ternary_2bit"

@dataclass
class LayerIR:
    layer_id: int
    op_type: str         # "linear", "rmsnorm", "embedding"
    weight: TensorIR
    in_features: int
    out_features: int

@dataclass
class ModelIR:
    arch: str
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    vocab_size: int
    seq_len: int
    layers: list[LayerIR] = field(default_factory=list)