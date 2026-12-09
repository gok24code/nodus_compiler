# Nodus Compiler — Teknik Yeterlilikler, Matematiksel Temeller ve Kod Referansı

Bu doküman, **Nodus Compiler** projesinin mühendislik yeterliliklerini, 1.58-bit kuantalama sonrası kalite çöküşünü engelleyen matematiksel mekanizmaları, `.nodus` ikili format şartnamesini ve depodaki **her dosya ile her fonksiyonun** ayrıntılı çalışma mantığını açıklar.

---

## 1. Teknik Yeterlilikler Özeti

Nodus Compiler, kuantalama farkındalığıyla (QAT/BitNet) **eğitilmemiş** standart FP16/FP32 yapay zeka modellerini yeniden eğitim gerektirmeden (Post-Training Quantization — PTQ) **1.58-bit ternary (`{-1, 0, +1}`)** biçime rehabilite edip sıkıştıran ve sıfır bağımlılıklı, `malloc` kullanmayan **C99 mikrodenetleyici (MCU) kodu** üreten uçtan uca bir derleyicidir.

| Alan | Teknik Yeterlilik |
| :--- | :--- |
| **Giriş Formatları** | HuggingFace / özel `.safetensors` (FP32, FP16, BF16, I8/I16/I32/I64 — harici kütüphane yoksa saf NumPy spec okuyucu) ve `.onnx` (`Gemm` `transB`, `MatMul` — harici `onnx` yoksa saf Python protobuf okuyucu) |
| **Sözlük Budama** | `embed_tokens` ve `lm_head` tensörlerinde `max_vocab` kırpması veya alan-özel `keep_token_ids` seçimi |
| **Rehabilitasyon Hattı** | Opsiyonel SmoothQuant kanal dengelemesi + $O(n \log b)$ blok-diyagonal FWHT (Hadamard) + Hessian tabanlı GPTQ sütun-sütun hata telafisi + kapalı-form optimal $\gamma$ ölçek ince ayarı + monotoniklik güvencesi |
| **Aykırı Değer (Outlier) Dayanımı** | 50x–75x kanal aykırı değeri altında düz RTN `< 0.85` kosinüs benzerliğine düşerken Nodus rehabilitasyonu **> 0.95** (tipik `~0.985`) kosinüs benzerliği ve `+10 dB` üzeri SNR kazancı sağlar |
| **Ağırlık Sıkıştırma** | 2-bit satır-bazlı paketleme (`4 ağırlık / bayt`) — teorik **16x** FP32 ağırlık sıkıştırması, 32-bayt hizalı ikili bloklar |
| **Çarpma-İçermeyen Çıkarım** | Ağırlık-aktivasyon çarpımı `int32_t` toplama/çıkarma (`+1` ekle, `-1` çıkar, `0` atla) ile yapılır; satır başına yalnızca 1 kayan nokta ölçek çarpımı vardır |
| **Statik Bellek (SRAM)** | `malloc` / heap kullanımı sıfırdır; 4-bayt hizalı tekil `NodusArena` bellek düzeni derleme anında `--sram` bütçesine karşı doğrulanır |
| **Taşınabilir C99 Motoru** | `-std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding` ile sıfır uyarı; `<math.h>` veya `libc` bağımlılığı yoktur (ESP32, STM32, RP2040, RISC-V, Cortex-M uyumlu) |
| **Bit-Doğru Doğrulama** | Python `NodusSimulator` ile yerel derlenmiş C99 motorunun çıktıları `float32` hassasiyetinde birebir örtüşür |

### Uçtan Uca Derleme Akışı

```mermaid
flowchart LR
    A[".safetensors / .onnx"] --> B["Frontend Loader & Vocab Pruner"]
    B --> C["ModelIR (FP32)"]
    C --> D["SmoothQuant (Opsiyonel) + Blok FWHT"]
    D --> E["Hessian GPTQ 1.58-bit + Optimal Gamma"]
    E --> F["2-Bit Packer (.nodus, 32B Hizalı)"]
    E --> G["Static SRAM Arena Planner"]
    F --> H["C99 Flash Header Codegen (.h)"]
    G --> H
    F --> I["Bit-Accurate Python Simulator"]
    H --> J["Freestanding C99 Runtime (MCU)"]
```

---

## 2. Arkasındaki Matematik

Standart FP16/FP32 modellerin 4-bit altında (özellikle 1.58-bit ternary seviyede) aniden anlam kaybına uğramasının iki temel matematiksel nedeni vardır:
1. **Aykırı Kanallar (Outliers):** Transformer aktivasyon ve ağırlıklarında bazı kanallar diğerlerinden 10x–100x daha büyük genliğe sahiptir. Tek bir global ölçek kullanıldığında bu kanallar dinamik aralığı tekeline alır ve normal kanalların tamamı `0`'a yuvarlanır.
2. **İlişkili Hata Birikimi (Uncorrelated Rounding):** Her ağırlığı bağımsız yuvarlamak (RTN), yüksek enerjili giriş yönlerindeki hataları birleştirerek katman çıktısında $\Delta y = (W - \hat{W}) x$ sapmasını büyütür.

Nodus Compiler bu iki problemi beş ardışık matematiksel katmanla çözer:

### 2.1. 1.58-Bit Ternary Temsil ve Optimal Ölçek

Her ağırlık $w_{ij} \in \mathbb{R}$, yalnızca üç ayrık seviyeden birine eşlenir:

$$q_{ij} \in \{-1, 0, +1\}, \quad \text{bilgi içeriği} = \log_2(3) \approx 1.58496 \text{ bit}$$

Temel **AbsMean** kuantalamasında ölçek:

$$\gamma_0 = \frac{1}{mn}\sum_{i,j} |W_{ij}| + \varepsilon, \qquad Q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W}{\gamma_0}\right), -1, +1\right)$$

Daha düşük $L_2$ hatası için Nodus, GPTQ öncesinde birkaç adımlı Lloyd-Max sabit-nokta yinelemesiyle başlangıç ölçeğini iyileştirir:

$$\gamma^{(t+1)} = \frac{\sum_{i,j} W_{ij} Q_{ij}^{(t)}}{\sum_{i,j} \left(Q_{ij}^{(t)}\right)^2}$$

Bu ifade, sabit $Q$ için $\|W - \gamma Q\|_F^2$ karesel hatasını analitik olarak minimize eden kapalı-form çözümdür.

### 2.2. SmoothQuant Kanal Dengelemesi (Opsiyonel)

Aktivasyon matrisi $X \in \mathbb{R}^{N \times d_{\text{in}}}$ ve ağırlık matrisi $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ verildiğinde her giriş kanalı $j$ için ölçek faktörü:

$$s_j = \frac{\max_n |X_{n,j}|^\alpha}{\max_i |W_{i,j}|^{1-\alpha}}, \qquad \alpha \in [0, 1]$$

Dönüşüm:

$$W' = W \operatorname{diag}(s), \qquad X' = X \operatorname{diag}(s)^{-1}$$

Çarpım değişmezliği:

$$X' (W')^T = \left(X \operatorname{diag}(s)^{-1}\right)\left(\operatorname{diag}(s) W^T\right) = X W^T$$

Böylece aktivasyonlardaki aşırı zirveler, katman çıktısı tek bir bit bile değişmeden ağırlıklara paylaştırılır.

### 2.3. Ortogonal Hadamard Rotasyonu ve $O(n \log b)$ Blok-Diyagonal FWHT

Sylvester inşasıyla tanımlanan $n = 2^k$ boyutlu ortonormal Hadamard matrisi:

$$H_1 = [1], \qquad H_{2m} = \frac{1}{\sqrt{2}}\begin{bmatrix} H_m & H_m \\ H_m & -H_m \end{bmatrix}$$

Temel özellikleri:
* **Simetri:** $H_n^T = H_n$
* **Ortogonallik:** $H_n H_n^T = I_n$
* **Çarpım Değişmezliği:** $(W H_n)(H_n^T x) = W (H_n H_n^T) x = W x$

Bir kanalda $M$ büyüklüğünde aykırı değer olduğunda $H_n$ bu enerjiyi $n$ kanalın tamamına $\pm M / \sqrt{n}$ genliğiyle eşit dağıtır; hem ağırlık hem aktivasyon dağılımı Gauss benzeri ve kuantalamaya son derece uyumlu hale gelir.

Gerçek modellerde $d_{\text{in}}$ her zaman 2'nin kuvveti olmadığı için (ör. `768`, `1536`, `3072`), Nodus $d_{\text{in}}$'i tam bölen en büyük $b = 2^k$ blok boyutunu seçer ve blok-diyagonal $H_{\text{blk}} = I_{d_{\text{in}}/b} \otimes H_b$ dönüşümünü $O(d_{\text{in}} \log b)$ maliyetli **Fast Walsh-Hadamard Transform (FWHT)** kelebekleriyle (hiç matris tahsis etmeden ve çarpma yapmadan, sadece toplama/çıkarma + son $1/\sqrt{b}$ ölçeğiyle) uygular.

### 2.4. Hessian Tabanlı GPTQ Hata Telafisi

Amaç, ağırlık farkını değil **katman çıktı hatasını** minimize etmektir:

$$\min_{\hat{W}} \| X W^T - X \hat{W}^T \|_F^2 = \min_{\hat{W}} \operatorname{tr}\!\left((W - \hat{W}) H (W - \hat{W})^T\right)$$

Burada kalibrasyon verisi $X \in \mathbb{R}^{N \times d_{\text{in}}}$ üzerinden ikinci derece duyarlılık (Hessian) matrisi:

$$H = \frac{2}{N} X^T X + \lambda I, \qquad \lambda = \text{damp\_percent} \cdot \frac{\operatorname{tr}(H)}{d_{\text{in}}}$$

Ölü kanallar ($\operatorname{diag}(H)_j \le 10^{-12}$) sıfırlanıp birim diyagonal atanır. Sayısal kararlılık için Cholesky başarısız olursa $\lambda$ uyarlamalı olarak $10\times$ artırılarak $H^{-1}$ elde edilir ve $H^{-1}$'in üst üçgen Cholesky faktörü $U$ ($U^T U = H^{-1}$) hesaplanır.

Sütun $j$ kuantalanırken oluşan hatayı kalan sütunlara en küçük karesel çıktı kaybıyla aktaran Schur tümleyeni güncellemesi $U$ cinsinden tam olarak şudur:

$$q_j = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w_j}{\gamma}\right), -1, +1\right), \qquad \delta_j = \frac{w_j - \gamma q_j}{U_{jj}}$$

$$W_{:, j+1:e} \leftarrow W_{:, j+1:e} - \delta_j \, U_{j, j+1:e}$$

Blok sonunda ($b_{\text{gptq}} = 128$) kalan tüm sütunlar tek bir BLAS/NumPy matris çarpımıyla (tembel toplu güncelleme) güncellenir:

$$W_{:, e:} \leftarrow W_{:, e:} - E_{\text{block}} \, U_{s:e, e:}$$

**1.58-Bit Özel Tasarım Kararları:**
* Hadamard rotasyonu tüm kanal diyagonallerini eşitlediği için rotasyon açıkken doğal sütun sırası (`actorder=False`) ve `damp_percent=0.05` kullanılır; bu, 1.58-bit'in dar `[-1, +1]` kırpma sınırında hata birikimi kaynaklı doygunluğu engeller.
* Rotasyon kapalıyken en yüksek Hessian diyagonalli kritik kanallar önce kuantalanır (`actorder=True`).
* **Monotoniklik Güvencesi:** GPTQ sonrasında çıktı MSE'si, optimal ölçekli RTN ile karşılaştırılır; aşırı kötü koşullu bir matriste GPTQ daha kötü sonuç üretirse otomatik olarak düşük-MSE çözüm korunur.

### 2.5. Kapalı-Form Çıktı Ölçeği İnce Ayarı

Kuantalanmış $W_q \in \{-1, 0, +1\}^{d_{\text{out}} \times d_{\text{in}}}$ belirlendikten sonra, C99 motorunun tek skaler `float gamma` parametresi çıktı hatasını $\|X W^T - \gamma X W_q^T\|_F^2$ doğrudan minimize edecek biçimde kapalı formda yenilenir:

$$\gamma^* = \frac{\langle X W^T,\; X W_q^T \rangle_F}{\|X W_q^T\|_F^2}$$

### 2.6. Dinamik INT8 Aktivasyon ve Çarpma-İçermeyen Matris Çarpımı

Çıkarım anında aktivasyon vektörü $x \in \mathbb{R}^{d_{\text{in}}}$ (gerekirse önce yerinde `nodus_fwht_f32` ile döndürülerek) dinamik simetrik AbsMax ile `int8_t`'ye dönüştürülür:

$$s_x = \frac{\max_j |x_j| + 10^{-8}}{127}, \qquad x_{q,j} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x_j}{s_x}\right), -127, +127\right)$$

Çıkış satırı $i$ için iç çarpım hiçbir donanım çarpması olmadan tam sayı toplama/çıkarma akümülatörüyle hesaplanır:

$$\text{acc}_i = \sum_{j:\, w_{ij}=+1} x_{q,j} \;-\; \sum_{j:\, w_{ij}=-1} x_{q,j} \;\in\; \mathbb{Z}_{32}, \qquad y_i = \text{acc}_i \cdot (\gamma \cdot s_x)$$

`int8_t` girişler $[-127, 127]$ aralığında olduğu için `int32_t` akümülatörü $d_{\text{in}} > 16\,000\,000$ boyutuna kadar taşma (overflow) yapmaz.

### 2.7. Kalite Metrikleri

* **Kosinüs Benzerliği:** $\cos(y, \hat{y}) = \frac{y \cdot \hat{y}}{\|y\|_2 \|\hat{y}\|_2}$ (hedef $> 0.95$)
* **MSE:** $\frac{1}{M}\sum (y - \hat{y})^2$
* **SNR (dB):** $10 \log_{10}\!\left(\frac{\operatorname{mean}(y^2)}{\operatorname{MSE}}\right)$
* **Seyreklik (Sparsity):** $\frac{\#\{w_{ij} = 0\}}{d_{\text{out}} d_{\text{in}}}$

---

## 3. `.nodus` İkili Format ve Statik Bellek Düzeni

### 3.1. 2-Bit Ağırlık Kodlaması

Her 4 ternary ağırlık `(w0, w1, w2, w3)` tek bir `uint8_t` baytına sıkıştırılır:

| Ternary Değer | 2-Bit Kod | Bit Konumu |
| :---: | :---: | :--- |
| `0` | `0b00` (`0`) | `w0`: bit `0..1` |
| `+1` | `0b01` (`1`) | `w1`: bit `2..3` |
| `-1` | `0b10` (`2`) | `w2`: bit `4..5` |
| *(rezerve)* | `0b11` (`3`) | `w3`: bit `6..7` |

$$\text{byte} = w_0 \mid (w_1 \ll 2) \mid (w_2 \ll 4) \mid (w_3 \ll 6)$$

Her satır `(in_features + 3) // 4` bayt kaplar; satır sonu 4'ün katı değilse `0b00` ile doldurulur.

### 3.2. `.nodus` v1 Dosya Yerleşimi (Little-Endian)

| Offset | Boyut | Yapı / İçerik |
| :--- | :--- | :--- |
| `0` | `64 B` | `NodusHeader` (`<IHHIIIIIIIII20s`): `magic_number=0x4E4F4455`, `version=1`, `quant_mode`, `dim`, `hidden_dim`, `n_layers`, `n_heads`, `vocab_size`, `seq_len`, `hadamard_block_size`, `layer_desc_offset`, `weights_offset`, `reserved[20]` |
| `64` | `4 * n_layers B` | `scale_table`: Her katmanın `float32` $\gamma$ ölçeği |
| `layer_desc_offset` | `16 * n_layers B` | `NodusLayerDesc[]` (`<IIII`): `in_features`, `out_features`, `weight_offset` (32B hizalı), `hadamard_block_size` |
| *(dolgu)* | `0..31 B` | `weights_offset` adresini 32-bayt sınırına hizalayan sıfır baytları |
| `weights_offset` | Değişken | Her katmanın satır-bazlı 2-bit paketlenmiş ağırlıkları; her katman bloğu ayrı ayrı **32-bayt** sınırına hizalanır |

### 3.3. Statik SRAM `NodusArena` Düzeni

Tek bir statik `uint8_t[NODUS_ARENA_SIZE]` dizisi içinde 4-bayt hizalı (ARM Cortex-M0 / RISC-V unaligned fault güvenli) yerleşim:

1. `x`: `float[dim]` (`dim * 4 B`)
2. `xb`: `float[dim]` (`dim * 4 B`)
3. `hb`: `float[hidden_dim]` (`hidden_dim * 4 B`)
4. `xq`: `int8_t[dim]` (`align4(dim) B`)
5. `logits`: `float[vocab_size]` (`vocab_size * 4 B`)

---

## 4. Dosya ve Fonksiyon Bazlı Tam Kod Referansı

### 4.1. `compiler.py` — Uçtan Uca Derleyici ve CLI

Tüm ön-uç, orta-uç, arka-uç ve simülasyon aşamalarını birleştiren ana orkestratördür.

* **`CompileConfig` (dataclass):** Derleme ayarlarını tutar (`max_vocab`, `max_sram_bytes`, `hadamard_block_size`, `enable_smoothquant`, `smooth_alpha`, `damp_percent`, `gptq_block_size`, `actorder`, `verify_bit_accurate`, `symbol_prefix`, `keep_token_ids`, `seed`).
* **`CompileReport` (dataclass):** Derleme sonucunu, sıkıştırma oranını, SRAM arena planını, katman bazlı RTN vs. Nodus kosinüs/SNR/seyreklik raporlarını ve üretilen `.nodus` / `.h` dosya yollarını döndürür.
* **`_resolve_layer_calibration(layer_name, in_features, calibration_inputs, running_acts, rng)`:** Her katman için kalibrasyon aktivasyonlarını çözer: önce katman adına özel sözlüğe bakar, yoksa bir önceki katmandan akan `running_acts` veya eşleşen global `calibration_inputs` matrisini kullanır; hiçbiri yoksa deterministik Gauss kalibrasyon verisi üretir.
* **`compile_model_ir(model_ir, out_dir, config, calibration_inputs)`:**
  1. `compute_arena_plan` ile SRAM bütçesini erken doğrular.
  2. Her katmanda `rehabilitate_and_quantize_layer` çalıştırır, ağırlıkları `int8` ternary ve `gamma` olarak günceller, metrikleri kaydeder ve sıralı katmanlarda aktivasyonları ilerletir.
  3. `export_nodus_binary` ile `.nodus` dosyasını yazar.
  4. `generate_c_model_header` ile C99 `.h` başlık dosyasını üretir.
  5. `verify_bit_accurate=True` ise `NodusSimulator` ile diskten geri okuyup FP32 referansına karşı bit-doğru kosinüs benzerliğini ölçer.
* **`compile_model(model_path, out_dir, config, calibration_inputs)`:** Diskteki model yolunu `load_model_to_ir` ile yükleyip `compile_model_ir` çağırır.
* **`main(argv)`:** `--model`, `--out-dir`, `--sram`, `--max-vocab`, `--hadamard-block`, `--calibration`, `--prefix`, `--no-verify`, `--json` argümanlarını işleyen komut satırı arayüzüdür.

---

### 4.2. `frontend/` — Ara Temsil (IR) ve Model Yükleyiciler

#### `frontend/ir.py`
* **`TensorIR` (dataclass):** Bir ağırlık veya bias tensörünü (`name`, `data`, `scale`, `dtype`) taşır.
* **`LayerIR` (dataclass):** Bir katmanı (`layer_id`, `op_type`, `weight`, `in_features`, `out_features`, `hadamard_block_size`, `bias`, `smooth_scales`, `metrics`) temsil eder.
* **`ModelIR` (dataclass):** Tüm modelin donanımdan bağımsız ara temsilidir (`arch`, `dim`, `hidden_dim`, `n_layers`, `n_heads`, `vocab_size`, `seq_len`, `layers`, `quant_mode`, `original_vocab_size`, `embed_tokens`, `lm_head`).
  * **`ModelIR.total_parameters()`:** Tüm katmanlar ile varsa `embed_tokens` ve `lm_head` tensörlerindeki toplam parametre sayısını döndürür.

#### `frontend/loader.py`
* **`_bf16_bytes_to_fp32(raw, shape)`:** Ham `bfloat16` baytlarını 16-bit sola kaydırarak (`uint32 << 16`) `float32` NumPy dizisine dönüştürür.
* **`load_safetensors_file(file_path)`:** `safetensors` kütüphanesi kuruluysa onu kullanır; yoksa açık Safetensors ikili formatını (8-bayt başlık uzunluğu + JSON + ham little-endian gövde) saf NumPy ile okur (`F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL`).
* **`save_safetensors_file(tensors, file_path)`:** NumPy tensör sözlüğünü geçerli `.safetensors` dosyası olarak diske yazar (kütüphane yoksa saf Python/NumPy ile 8-bayt hizalı JSON başlığı oluşturur).
* **`_read_varint(buf, pos)`:** Protobuf taban-128 değişken uzunluklu tam sayısını (`varint`) çözer.
* **`_iter_protobuf_fields(buf)`:** Protobuf ikili akışındaki `(field_num, wire_type, val)` üçlülerini gezer (`varint`, `64-bit`, `length-delimited`, `32-bit`).
* **`_parse_onnx_tensor_proto(buf)`:** ONNX `TensorProto` mesajından şekil (`dims`), veri tipi (`data_type`), isim (`name`) ve veriyi (`raw_data` veya `float_data`/`double_data`/`int32_data`/`int64_data`) çözüp NumPy dizisine çevirir.
* **`_parse_onnx_node_proto(buf)`:** ONNX `NodeProto` mesajından `op_type`, `inputs`, `outputs` ve `Gemm` için `transB` özniteliğini çıkarır.
* **`_load_onnx_raw(file_path)`:** `onnx` kütüphanesi kuruluysa `onnx.load` + `numpy_helper.to_array` kullanır; değilse `_iter_protobuf_fields` üzerinden `ModelProto -> GraphProto -> initializer & node` içeriğini saf Python ile ayrıştırır.
* **`prune_vocabulary_tensor(arr, max_vocab, keep_token_ids, vocab_axis)`:** Embedding veya LM-head tensörünü belirtilen eksende `max_vocab` boyutuna kırpar ya da `keep_token_ids` indekslerini seçerek sözlüğü budar.
* **`_natural_sort_key(text)`:** Katman adlarını doğal katman numarasına ve Transformer ileri geçiş (forward) alt-katman sırasına (`q_proj -> k_proj -> v_proj -> o_proj -> gate_proj -> up_proj -> down_proj -> w1 -> w3 -> w2 -> fc1 -> fc2`) göre sıralar.
* **`_extract_special_tensor(tensors, candidate_keys)`:** HuggingFace veya özel adlandırma kurallarına göre `embed_tokens` / `lm_head` tensörlerini tespit eder.
* **`_build_ir_from_tensors(tensors, config, max_vocab, keep_token_ids, default_arch, weight_order)`:** Ham tensör sözlüğünden ve isteğe bağlı `config.json`'dan sözlüğü budanmış, katmanları sıralanmış ve boyutları çıkarsanmış `ModelIR` inşa eder.
* **`load_onnx_to_ir(onnx_path, max_vocab, keep_token_ids)`:** `.onnx` dosyasındaki `Gemm` (`transB=0` ise transpoze ederek) ve `MatMul` (transpoze ederek) ağırlıklarını çıkarıp `ModelIR` döndürür.
* **`load_model_to_ir(model_path, max_vocab, keep_token_ids)`:** Verilen yolun `.onnx` dosyası, tek `.safetensors` dosyası veya `config.json + *.safetensors` dizini olup olmadığını otomatik algılayarak `ModelIR` yükler.

#### `frontend/__init__.py`
* `ir.py` ve `loader.py` genel API sembollerini dışa aktarır.

---

### 4.3. `nodus_math/` — Matematik Çekirdeği ve Rehabilitasyon Motoru

#### `nodus_math/core/hadamard.py`
* **`is_power_of_two(n)`:** `n >= 1` ve `(n & (n - 1)) == 0` bit testiyle `n`'in 2'nin kuvveti olup olmadığını döndürür.
* **`largest_power_of_two_divisor(dim, max_block)`:** `dim & -dim` bit hilesiyle `dim`'i tam bölen ve `max_block`'u aşmayan en büyük 2'nin kuvveti blok boyutunu döndürür.
* **`generate_hadamard(n)`:** Sylvester özyinelemesiyle $n \times n$ ortonormal Hadamard matrisi üretir; `n` 2'nin kuvveti değilse `ValueError` fırlatır.
* **`fwht_1d(x, block_size)`:** 1D veya çok boyutlu dizinin son eksenine $O(n \log b)$ blok-diyagonal Fast Walsh-Hadamard Transform uygular ve $1/\sqrt{b}$ ile normalize eder.
* **`apply_hadamard_rotation(W, x, block_size)`:** `W` `(out, in)` ve 1D/2D `x` `(..., in)` üzerinde aynı blok-diyagonal FWHT'yi uygulayarak $(W_{\text{rot}}, x_{\text{rot}})$ ikilisini döndürür.

#### `nodus_math/core/gptq_ternary.py`
* **`QuantizationMetrics` (dataclass):** `cosine_similarity`, `mse`, `snr_db`, `sparsity` alanlarını taşır.
* **`QuantizationResult` (dataclass):** `W_q` (`int8`), `gamma` (`float`) ve `metrics` (`QuantizationMetrics`) döndürür.
* **`RehabilitationResult` (dataclass):** `W_q`, `gamma`, `hadamard_block_size`, `smooth_scales`, `baseline_metrics` (düz RTN) ve `rehabilitated_metrics` (Nodus) alanlarını taşır.
* **`quantize_ternary_absmean(W)`:** `AbsMean` ölçeğiyle FP32/FP64 matrisi `{-1, 0, +1}` (`int8`) ve `gamma` ikilisine çevirir; tamamen sıfır matrislerde sıfıra bölmeyi engeller.
* **`quantize_activation_int8(x)`:** 1D veya 2D aktivasyonları dinamik AbsMax ile `[-127, 127]` `int8` aralığına ve `scale_x` ölçeğine dönüştürür.
* **`evaluate_cosine_similarity(y_ref, y_approx)`:** 1D vektör veya 2D örnek yığınlarında ortalama kosinüs benzerliğini hesaplar; sıfır norm uç durumlarını güvenli işler.
* **`compute_metrics(y_ref, y_approx, W_q)`:** Referans ve yaklaşık çıktılar arasında kosinüs benzerliği, MSE, SNR (dB) ve ternary sıfır seyreklik oranını hesaplar.
* **`compute_smooth_scales(W, X, alpha, eps)`:** SmoothQuant kanal geçiş ölçeklerini $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ formülüyle hesaplar ve `[1e-4, 1e4]` aralığında sınırlar.
* **`apply_channel_smoothing(W, X, scales)`:** $W' = W \operatorname{diag}(s)$ ve $X' = X \operatorname{diag}(s)^{-1}$ dönüşümünü uygular.
* **`_optimal_ternary_scale(W, n_iters)`:** $L_2$-optimal başlangıç ternary ölçeğini $\gamma = \langle W, Q \rangle / \|Q\|_F^2$ sabit-nokta yinelemesiyle hesaplar.
* **`_compute_hessian_inv_cholesky(H, damp_percent)`:** Uyarlamalı sönümleme ile $H$'yi pozitif-tanımlı hale getirip $H^{-1}$'in üst üçgen Cholesky faktörü $U$'yu ($U^T U = H^{-1}$) kararlı biçimde hesaplar.
* **`_eval_int8_matmul(W_q, gamma, X)`:** C99 çalışma zamanıyla aynı örnek-bazlı dinamik INT8 aktivasyon ölçeklemesini kullanarak ternary matris çarpımını simüle eder.
* **`quantize_ternary_gptq(W, X_calib, damp_percent, block_size, actorder, refine_scale)`:** Hessian kurulumu, ölü kanal temizliği, isteğe bağlı `actorder` permütasyonu, bloklu GPTQ hata aktarımı, kapalı-form çıktı ölçeği ince ayarı ve RTN monotoniklik güvencesiyle 1.58-bit kuantalama gerçekleştirir.
* **`rehabilitate_and_quantize_layer(...)`:** Düz RTN temel ölçümünü alır, opsiyonel SmoothQuant + blok FWHT rotasyonu + Hessian GPTQ çalıştırır ve öncesi/sonrası kalite raporunu `RehabilitationResult` olarak döndürür.

#### `nodus_math/core/__init__.py` ve `nodus_math/__init__.py`
* Matematik çekirdeğinin tüm fonksiyon ve veri sınıflarını paket seviyesinde dışa aktarır.

---

### 4.4. `backend/` — 2-Bit Paketleme, Bellek Planlama ve C99 Kod Üretimi

#### `backend/bit_packer.py`
* **`_align_up(value, alignment)`:** Verilen bayt sayısını bir sonraki `alignment` (ör. 32 bayt) katına yukarı yuvarlar.
* **`pack_ternary_row(row)`:** 1D `{-1, 0, +1}` dizisini doğrulayıp 4'ün katına sıfır dolgular ve vektörize bit kaydırma ile `uint8` baytlara paketler.
* **`pack_ternary_matrix(W_q)`:** 2D `(out_features, in_features)` ternary matrisini satır-bazlı `(out_features, (in_features + 3) // 4)` `uint8` matrisine paketler.
* **`export_nodus_binary(model_ir, out_path)`:** 64-bayt `NodusHeader`, `float32` `scale_table`, 16-bayt `NodusLayerDesc[]` ve 32-bayt hizalı paketli ağırlık bloklarını `.nodus` dosyasına yazar; boyut özetini sözlük olarak döndürür.

#### `backend/memory_planner.py`
* **`_align4(n)`:** Bayt boyutunu 4-bayt hizalama sınırına yukarı yuvarlar.
* **`compute_arena_plan(model_ir, max_sram_bytes)`:** `x`, `xb`, `hb`, `xq` (4B hizalı) ve `logits` tamponlarının boyutlarını ve başlangıç offset'lerini hesaplar; `total_bytes > max_sram_bytes` ise `MemoryError` fırlatır.

#### `backend/c99_codegen.py`
* **`_sanitize_guard(path)`:** Çıktı dosya adından geçerli bir C99 `#ifndef` include guard makrosu üretir.
* **`generate_c_model_header(nodus_bin_path, arena_plan, out_header_path, symbol_prefix)`:** `.nodus` ikili dosyasını okuyup include guard, `<stdint.h>`, `NODUS_ARENA_SIZE` (SRAM), `NODUS_FLASH_SIZE` (Flash), tampon offset sabitleri ve `static const uint8_t <prefix>_weights_flash[]` hex dizisi içeren bağımsız `.h` dosyasını üretir.

#### `backend/__init__.py`
* Paketleyici, bellek planlayıcı ve C99 kod üretici sabit/fonksiyonlarını dışa aktarır.

---

### 4.5. `simulator/` — Bit-Doğru Donanım Referans Simülatörü

#### `simulator/bit_accurate.py`
* **`NodusLayerBinary` (dataclass):** `.nodus` dosyasından çözülen tek katman metadata ve paketli ağırlıklarını tutar.
* **`NodusBinaryModel` (dataclass):** `.nodus` dosyasının çözülmüş başlık bilgilerini ve katman listesini tutar.
* **`unpack_byte(byte_val)`:** Tek `uint8` bayttan 4 adet `{-1, 0, +1}` ağırlığını bit maskeleriyle çözer (`0b11` gelirse `ValueError` fırlatır).
* **`unpack_ternary_row(packed_row, in_features)`:** Paketlenmiş 1D satırı `in_features` uzunluğunda `int8` dizisine geri açar.
* **`unpack_ternary_matrix(packed_weights, out_features, in_features)`:** Satır-bazlı 2-bit paketli matrisi arama tablosu (LUT) ile vektörize biçimde `(out_features, in_features)` `int8` matrisine açar.
* **`_inv_sqrt_pow2_f32(block_size)`:** C99 tarafındaki `nodus_inv_sqrt_pow2` ile birebir aynı IEEE-754 `float32` normalizasyon katsayısını üretir.
* **`fwht_f32_hw(x, block_size)`:** C99 `nodus_fwht_f32` ile aynı `float32` kelebek sırasıyla FWHT uygular.
* **`quantize_activation_int8_hw(x)`:** C99 `nodus_quantize_activation_int8` ile aynı yarı-sıfırdan-uzağa yuvarlama (round-half-away-from-zero) ve `float32` ölçekleme mantığını çalıştırır.
* **`matmul_158_reference(packed_weights, x_q, gamma, scale_x, in_features, out_features)`:** C99 `nodus_matmul_158` ile aynı çarpma-içermeyen `int32` toplama/çıkarma döngüsünü çalıştırıp `float32` çıktı vektörü döndürür.
* **`load_nodus_binary(path)`:** `.nodus` dosyasını diskten okuyup `magic_number`, `version`, sınır kontrolleri, ölçek tablosu, katman tanımlayıcıları ve ağırlık bloklarını doğrular.
* **`NodusSimulator` (class):**
  * **`__init__(binary_model)`:** Çözülmüş `NodusBinaryModel` ile simülatörü başlatır.
  * **`from_file(path)`:** `.nodus` dosyasını yükleyip `NodusSimulator` örneği döndürür.
  * **`forward_layer(layer_idx, x)`:** İlgili katmanda (gerekirse) `fwht_f32_hw` + `quantize_activation_int8_hw` + `matmul_158_reference` çalıştırır.
  * **`forward_sequential(x)`:** Tüm katmanları sırayla işletir.

#### `simulator/__init__.py`
* Simülatör sınıfı ve yardımcı fonksiyonlarını dışa aktarır.

---

### 4.6. `runtime_c/` — Sıfır Bağımlılıklı Saf C99 MCU Motoru

#### `runtime_c/nodus_runtime.h`
* **Makrolar:** `NODUS_MAGIC_NUMBER` (`0x4E4F4455u`), `NODUS_FORMAT_VERSION` (`1u`) ve hata kodları (`NODUS_OK`, `NODUS_ERR_NULL`, `NODUS_ERR_MAGIC`, `NODUS_ERR_VERSION`, `NODUS_ERR_NOMEM`, `NODUS_ERR_INVALID`).
* **`NodusHeader` (packed struct, 64 B):** Python `HEADER_STRUCT` ile birebir hizalı ikili başlık yapısı (C99 derleme-zamanı 64-bayt boyut kontrolüyle korunur).
* **`NodusLayerDesc` (packed struct, 16 B):** Katman boyutlarını, 32B hizalı ağırlık offset'ini ve FWHT blok boyutunu tutar (derleme-zamanı 16-bayt boyut kontrolüyle korunur).
* **`NodusArena` (struct):** Statik SRAM çalışma tamponlarının işaretçileri (`x`, `xb`, `hb`, `xq`, `logits`).
* **`NodusModel` (struct):** Flash içindeki `header`, `scale_table`, `layer_descs` ve `packed_weights` salt-okunur işaretçileri.

#### `runtime_c/nodus_runtime.c`
* **`nodus_align4(n)` (static):** Boyutu 4-bayt sınırına hizalar.
* **`nodus_is_pow2(n)` (static):** `n`'in pozitif 2'nin kuvveti olduğunu denetler.
* **`nodus_inv_sqrt_pow2(block_size)` (static):** `<math.h>` kullanmadan herhangi bir $2^k$ blok boyutu için tam `float32` $1/\sqrt{2^k}$ katsayısını hesaplar (`b >= 4` için `0.5f`, kalan `2` için `1/sqrt(2)`).
* **`nodus_init(model, flash_base_ptr)`:** Flash başlangıcını `NodusHeader` olarak doğrular (`magic_number`, `version`) ve `scale_table`, `layer_descs`, `packed_weights` işaretçilerini konumlandırır (eski/basit 0-offset ikili bloklarla da uyumludur).
* **`nodus_arena_init(arena, buffer, buffer_size, header)`:** Kullanıcı tarafından ayrılmış statik bellek dizisini `malloc` kullanmadan 4-bayt hizalı `NodusArena` tamponlarına böler; tampon yetmezse `NODUS_ERR_NOMEM` döndürür.
* **`nodus_fwht_f32(x, n, block_size)`:** Yerinde (in-place) $O(n \log b)$ blok-diyagonal Fast Walsh-Hadamard Transform uygular.
* **`nodus_quantize_activation_int8(x_q, x, n)`:** `<math.h>` kullanmadan `float` aktivasyon vektörünü dinamik AbsMax ile `[-127, 127]` `int8_t`'ye kuantalar ve `scale_x` döndürür.
* **`nodus_matmul_158(out, x_q, w_packed, in_features, out_features, gamma, scale_x)`:** Satır-bazlı 2-bit ağırlıkları 4'erli açarak çarpma kullanmadan `int32_t acc` üzerine ekler/çıkarır; `in_features % 4 != 0` ise kuyruk elemanlarını güvenli işler ve satır sonunda `(float)acc * (gamma * scale_x)` yazar.
* **`nodus_layer_forward(model, layer_idx, out, in, scratch_f32, scratch_i8)`:** Tek bir katman için giriş kopyalama, gerekiyorsa `nodus_fwht_f32`, `nodus_quantize_activation_int8` ve `nodus_matmul_158` adımlarını uçtan uca yürütür.

---

### 4.7. `tests/test_nodus_compiler.py` — Otomatik Doğrulama Süiti

Standart `unittest` ile harici test aracı gerektirmeden çalışan 13 kapsamlı test içerir:

* **ONNX Protobuf Yardımcıları:** `_pb_varint`, `_pb_bytes`, `_pb_int`, `_make_onnx_tensor`, `_make_onnx_node`, `_write_minimal_onnx` — testlerde gerçek geçerli `.onnx` ikili dosyaları üretir.
* **`TestPhase1MathCore`:**
  * `test_hadamard_orthonormality_and_validation`: $H H^T = I$ ve geçersiz boyutlarda `ValueError`.
  * `test_fwht_matches_dense_and_supports_non_power_of_two`: `fwht_1d == W @ H` ve 96 boyutlu blok FWHT değişmezliği.
  * `test_smoothquant_channel_equivalence`: SmoothQuant çarpım eşdeğerliği.
  * `test_rehabilitation_recovers_accuracy_under_extreme_outliers`: 75x/55x aktivasyon ve 18x ağırlık aykırı değerlerinde RTN `< 0.85` iken Nodus `> 0.95` kosinüs ve `+10 dB` SNR kurtarma doğrulaması.
  * `test_zero_matrix_edge_case`: Tamamen sıfır matrislerde güvenli davranış.
* **`TestPhase2FrontendLoaders`:**
  * `test_safetensors_loader_and_vocab_pruning`: HuggingFace düzeni, alt-katman forward sıralaması, `max_vocab` ve `keep_token_ids` sözlük budaması.
  * `test_onnx_loader`: `Gemm(transB=1)` ve `MatMul` transpoze yükleme doğrulaması.
* **`TestPhase3PackerMemoryAndSimulator`:**
  * `test_bit_packing_roundtrip_arbitrary_lengths`: 4'ün katı olmayanlar dahil tüm uzunluklarda kayıpsız paketleme/açma.
  * `test_memory_planner_enforces_sram_budget`: 4B hizalı offset doğruluğu ve SRAM aşımında `MemoryError`.
  * `test_matmul_158_reference_matches_int32_exact`: Tam `int32` referansıyla birebir eşleşme.
  * `test_binary_export_alignment_and_codegen_arena_size`: 64B başlık, 32B hizalama ve `.h` içinde `NODUS_ARENA_SIZE != NODUS_FLASH_SIZE` kontrolü.
* **`TestPhase4And5EndToEndPythonAndC99`:**
  * `test_end_to_end_compile_and_bit_exact_c99_execution`: 2 katmanlı outlier'lı `.safetensors` modelini derler, üretilen `nodus_model.h` + `runtime_c/nodus_runtime.c`'yi gerçek `cc -std=c99 -Wall -Wextra -Werror -pedantic` ile derleyip çalıştırır; C99 çıktısının Python `NodusSimulator` ile birebir örtüştüğünü (`atol=1e-5`) ve FP32 referansına göre `> 0.95` kosinüs benzerliğini koruduğunu kanıtlar.
  * `test_cli_entrypoint`: CLI üzerinden `.onnx` derleme ve `--json` rapor doğrulaması.

---

## 5. Mimari Sınırlar ve Sonraki Adımlar

Şeffaf mühendislik açısından mevcut kapsam ve olası genişletme alanları:
* **Mevcut Kapsam:** Lineer projeksiyonların (MLP, Attention Q/K/V/O, LM-head) 1.58-bit rehabilitasyonu, 2-bit paketleme, statik SRAM planlama, bit-doğru simülasyon ve freestanding C99 lineer katman çıkarımı tam ve doğrulanmıştır.
* **Sonraki Adımlar (Tam Autoregressive Transformer Runtime İçin):** C99 tarafına `RMSNorm`, `RoPE`, `SiLU/SwiGLU`, `Softmax` ve `KV-Cache` tamponları ile model mimarisine özel token-by-token decoder döngüsü eklenebilir; ayrıca TFLite Micro (TFLM) entegrasyonu istenirse `nodus_matmul_158` özel operatör (custom op) olarak TFLM çalışma zamanına bağlanabilir.
