from dataclasses import dataclass, field
import numpy as np


@dataclass
class TensorIR:
    name: str
    data: np.ndarray
    scale: float | np.ndarray = 1.0
    dtype: str = "fp32"  # "fp32", "int8", "ternary_158", "ternary_2bit"


@dataclass
class LayerIR:
    layer_id: int
    op_type: str  # "linear", "rmsnorm", "embedding"
    weight: TensorIR
    in_features: int
    out_features: int
    hadamard_block_size: int = 0
    group_size: int = 0
    bias: TensorIR | None = None
    smooth_scales: np.ndarray | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    salient_indices: np.ndarray | None = None
    residual_weights: np.ndarray | None = None
    residual_scales: np.ndarray | None = None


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
    quant_mode: int = 1  # 1: 1.58-bit ternary, 2: 1.58-bit ternary + online Hadamard
    original_vocab_size: int = 0
    embed_tokens: TensorIR | None = None
    lm_head: TensorIR | None = None

    def total_parameters(self) -> int:
        total = sum(int(layer.weight.data.size) for layer in self.layers)
        if self.embed_tokens is not None:
            total += int(self.embed_tokens.data.size)
        if self.lm_head is not None:
            total += int(self.lm_head.data.size)
        return total
