# Nodus Compiler Test & Benchmark Paketi (`tests/`)

Bu klasör; tüm birim testlerini, donanım C99 parite testlerini, çevrimdışı kalibrasyon/test verilerini ve tek komutta benchmark + PDF/Markdown belge üreten orkestratörü içerir.

## Klasör İçeriği
- `run_all_and_generate_report.py` & `run_all.sh`: Tek komutta C99 freestanding kontrolü → `unittest` → `tinyml_hdr_model` CLI derleme → benchmark ölçümü → 300 DPI PNG + `NODUS_BENCHMARK_REPORT.pdf` + `NODUS_BENCHMARK_REPORT.md` üretir.
- `test_nodus_compiler.py`: Hadamard/GPTQ/Lloyd-Max, safetensors/ONNX frontend, `.nodus v1/v2/v3` binary paketleme, freestanding C99 Transformer primitifleri ve Python↔C99 bit-exact testleri (19 test).
- `test_nodus_eval.py`: PyTorch hibrit ileri yayılım kalibrasyonu, TinyML C99 benchmarkı ve akışlı PPL/KL testi (4 test).
- `data/benchmark_config.json`: LLM model listesi (`SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`), `group_size`, sekans uzunlukları ve örnek promptlar.
- `data/wikitext2_splits.json`: Çevrimdışı hazır WikiText-2 kalibrasyon (`train`) ve doğrulama (`test`) metin dilimleri.
- `data/tinyml_datasets.npz`: 6-sınıflı IMU ve 16-sınıflı HDR stress TinyML eğitim/test dizileri.
- `data/tinyml_hdr_model/`: Doğrudan `compiler.py` CLI testine hazır FP32 `.safetensors` + `config.json` + gerçek aktivasyon `.npz` kalibrasyon verisi.
- `requirements-bench.txt`: LLM + grafik + PDF üretimi için gereken paket listesi.

## Hazır Komutlar (`nodus_compiler` kök klasöründen)

1. **Hızlı Çevrimdışı Test + C99 + TinyML Benchmark + PDF (~5 sn, internet gerekmez):**
   `./tests/run_all.sh --quick`

2. **Tam Paket (Tüm Testler + Tüm HuggingFace LLM'ler + C99 + Grafik + PDF + MD):**
   `./tests/run_all.sh`

3. **Yalnızca Tek Bir Modeli (ör. Alibaba Qwen) Ölçüp Belge Üretme:**
   `./tests/run_all.sh --models Qwen/Qwen2.5-0.5B`

4. **İnternet Olmadan Sadece Yerel Önbellekteki HF Modelleriyle Çalıştırma:**
   `HF_HUB_OFFLINE=1 ./tests/run_all.sh`
