import json
from safetensors.numpy import load_file
from .ir import ModelIR, LayerIR, TensorIR

def load_model_to_ir(model_dir: str, max_vocab: int = 4096) -> ModelIR:
    """
    config.json ve model.safetensors dosyalarını okuyup sözlüğü budanmış ModelIR döndürür.
    """
    # TODO 1: model_dir/config.json dosyasını oku (dim, hidden_dim, n_layers, n_heads, max_position_embeddings)
    # TODO 2: load_file(f"{model_dir}/model.safetensors") ile tensör sözlüğünü yükle
    # TODO 3: embed_tokens ve lm_head tensörlerinin ilk max_vocab satırını kes (slicing)
    # TODO 4: Her katmanı LayerIR ve TensorIR içine sarıp ModelIR.layers listesine ekle
    pass