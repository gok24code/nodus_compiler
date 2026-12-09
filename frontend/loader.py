import json
from safetensors.numpy import load_file
from .ir import ModelIR, LayerIR, TensorIR

def load_model_to_ir(model_dir: str, max_vocab: int = 4096) -> ModelIR:
    """
    config.json ve model.safetensors dosyalarını okuyup sözlüğü budanmış ModelIR döndürür.
    """
    # TODO 1: model_dir/config.json dosyasını oku (dim, hidden_dim, n_layers, n_heads, max_position_embeddings)
    with open(f"{model_dir}/config.json", "r") as f:
        config = json.load(f)
    # TODO 2: load_file(f"{model_dir}/model.safetensors") ile tensör sözlüğünü yükle
    tensors = load_file(f"{model_dir}/model.safetensors")
    # TODO 3: embed_tokens ve lm_head tensörlerinin ilk max_vocab satırını kes (slicing)
    tensors["embed_tokens"] = tensors["embed_tokens"][:max_vocab]
    tensors["lm_head"] = tensors["lm_head"][:max_vocab]
    # TODO 4: Her katmanı LayerIR ve TensorIR içine sarmalayıp ModelIR.layers listesine ekle
    layers_ir = []
    for i in range(config["n_layers"]):
        weight = TensorIR(
            name=f"layer_{i}_weight",
            data=tensors[f"layers.{i}.weight"],
            scale=1.0,
            dtype="fp32"
        )
        layer_ir = LayerIR(
            layer_id=i,
            op_type="linear",  # Örnek olarak linear
            weight=weight,
            in_features=weight.data.shape[1],
            out_features=weight.data.shape[0]
        )
        layers_ir.append(layer_ir)
    # TODO 5: ModelIR nesnesini oluştur ve döndür
    model_ir = ModelIR(
        arch="custom_arch",
        dim=config["dim"],
        hidden_dim=config["hidden_dim"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        vocab_size=max_vocab,
        seq_len=config["max_position_embeddings"],
        layers=layers_ir
    )
    return model_ir