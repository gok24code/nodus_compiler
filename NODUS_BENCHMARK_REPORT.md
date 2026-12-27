# Nodus Compiler v3 — Karşılaştırmalı Benchmark ve Rehabilitasyon Raporu

**Tarih (UTC):** 2026-12-26  
**Ortam:** macOS-27.3-arm64 | Python 3.14.5 | PyTorch 2.15.0 | NumPy 2.5.5 | 4 CPU Thread  
**C99 Derleyici Kontrolü:** `cc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding` (0 uyarı)

---

## 1. Yönetici Özeti ve Temel Bulgular

Bu çalışma, QAT (Quantization-Aware Training) uygulanmadan eğitilmiş ("uyumsuz") yapay zeka modellerini 1.58-bit ternary forma dönüştüren **Nodus Compiler v3** boru hattının deneysel doğrulamasını, önceki başarısızlıkların kök neden analizini (`Qwen2.5-0.5B` örneği) ve alternatif kuantalama yöntemleriyle (`FP32`, `W8A8`, `W4A8`, `Naive 1.58b RTN`, `Legacy v2`, `Nodus v3`, `Nodus Salient+`) adil karşılaştırmasını sunar.

- **Alibaba `Qwen2.5-0.5B` Kök Neden Kanıtı:** Eski pipeline (`Legacy v2`: yapay Gaussian kalibrasyon + `bias` atma + `per-row`) **PPL = 29,060,515** (`Top-1 = %0.0`) ile tamamen anlamsız çıktı üretiyordu. `Nodus v3` (`group_size=64` + gerçek ileri yayılım kalibrasyonu + `Q/K/V` bias koruması) PPL değerini **295.03** seviyesine (~**98,500x** düşüş) indirdi; `Nodus Salient+` ise **%33.14 Top-1**, **0.7003 Logit Cosine** ve olgusal `"Tokyo."` yanıtını geri kazandırdı.
- **Bias Kritikliği Ablazyonu:** `Qwen2.5-0.5B` üzerinde `group=64` ve gerçek aktivasyonlar korunsa dahi yalnızca `q/k/v` bias vektörlerinin düşürülmesi PPL değerini **11,735,017** seviyesine çökertmektedir (`Top-1 = %0.1`).
- **`SmolLM2-360M` (QAT'sız) Kurtarma:** `Legacy v2` (**PPL = 10,383,418**) ve `Naive 1.58b` (**PPL = 1,087,207**) karşısında `Nodus v3` **PPL = 170.25** ve `Nodus Salient+` **PPL = 158.30** (`Top-1 = %38.71`, `Logit Cosine = 0.7949`, `5.86x` FP16 lineer sıkıştırma) seviyesine ulaştı.
- **Gömülü TinyML & Gerçek C99 Çıktısı:** Hem 6-sınıflı IMU MLP (`10.44 KB` Flash, `9.49x` sıkıştırma, `1,112 B` SRAM, `40.83 us/çıkış`) hem 48x kanal ölçek farklı 16-sınıflı HDR Stress MLP (`10.94 KB` Flash, `9.51x`, `1,152 B` SRAM, `40.12 us/çıkış`) gerçek `cc -O2 -std=c99` ikilisinde **%100.00 doğruluk** ve `|y_C99 - y_Python| <= 9.54e-7` ile çalıştı (`Legacy v2` %93.83'e düşmüştü).

---

## 2. Önceki Alibaba Qwen Başarısızlığının 4 Kök Nedeni

1. **Yapay Kalibrasyon ve Transformer Akışı Eksikliği:** `compiler.py` önceden yalnızca izole 2B `Linear` katmanları düz matris çarpımıyla (`running_acts @ W.T`) ve sentetik Gaussian gürültüyle kalibre ediyordu. `RMSNorm + RoPE + GQA Attention + SwiGLU` dağılımı yakalanmadığı için GPTQ Hessian yönlendirmesi hatalı çalıştı.
2. **Bias Kaybı (Qwen2.5 Q/K/V Katmanları):** Eski `.nodus v1/v2` ve `nodus_runtime.c` bias yüklemiyordu. Ablazyon testimiz bias kaybının tek başına `PPL = 295 -> 11.74M` çöküşüne yol açtığını kanıtladı.
3. **Satır İçi Heterojenlik (`per-row` vs `group_size=64`):** `Qwen2.5` üzerinde yalnızca gerçek kalibrasyon + bias ile `per-row` **PPL = 731.31** verirken `group_size=64` + ortak ridge LS ölçek ayarı bunu **295.03** seviyesine indirdi (2.48x ek iyileşme).
4. **Sözlük Budama / LM Head Sıkıştırma Tuzağı:** Qwen'in 151.936 tokenlik sözlüğünü `max_vocab=4096` ile budamak veya `lm_head` matrisini 1.58-bite indirmek çıkış dağılımını bozar (`Top-1: %32.0 -> %30.2`, `PPL: 295 -> 313`).

---

## 3. Karşılaştırmalı Grafikler

- ![LLM PPL ve Sadakat](figures/bench_01_llm_ppl_top1.png)
- ![Qwen2.5 Çöküş Anatomisi](figures/bench_02_qwen_failure_anatomy.png)
- ![Boyut Kalite Pareto](figures/bench_03_pareto_memory_quality.png)
- ![TinyML ve C99 Donanım Doğrulaması](figures/bench_04_tinyml_c99_deployment.png)

---

## 4. Büyük Dil Modelleri (LLM) WikiText-2 Ölçümleri

*(Her modelde `wikitext-2-raw-v1` train bölümünden 2,048 token kalibrasyon, test bölümünden 1,524 bağımsız token doğrulama olarak kullanılmıştır.)*

### 4.1. `HuggingFaceTB/SmolLM2-135M` (134.52M Parametre, QKV Bias = Hayır)

| Yöntem | PPL | Δ FP32 | KL Div | Top-1 | Top-5 | Cosine | Lineer Boyut | Bit/Ağırlık (Sık.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 (Referans) | 37.79 | 1.00x | 0.000 | 100.0% | 100.0% | 1.0000 | 405.0 MB | 32.00b |
| W8A8 RTN | 44.85 | 1.19x | 0.181 | 88.7% | 98.8% | 0.9904 | 101.8 MB | 8.05b (1.99x FP16) |
| W4A8 RTN (g=64) | 59.44 | 1.57x | 0.459 | 63.3% | 89.6% | 0.9090 | 57.0 MB | 4.50b (3.56x FP16) |
| Naive 1.58b RTN | 7,703,823 | 204Kx | 12.252 | 0.0% | 0.8% | 0.0120 | 25.3 MB | 2.00b (8.00x FP16) |
| Nodus Legacy v2 | 18,916,573 | 501Kx | 12.947 | 0.0% | 0.3% | -0.0079 | 25.9 MB | 2.05b (7.82x FP16) |
| **Nodus v3 (g=64 + Calib)** | **292.00** | **7.73x** | **2.216** | **33.1%** | **57.0%** | **0.3346** | **31.6 MB** | **2.50b (6.40x FP16)** |
| **Nodus Salient+ (g=64 + %10)** | **264.58** | **7.00x** | **2.128** | **33.7%** | **57.4%** | **0.3370** | **34.9 MB** | **2.76b (5.81x FP16)** |

### 4.2. `HuggingFaceTB/SmolLM2-360M` (361.82M Parametre, QKV Bias = Hayır)

| Yöntem | PPL | Δ FP32 | KL Div | Top-1 | Top-5 | Cosine | Lineer Boyut | Bit/Ağırlık (Sık.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 (Referans) | 28.43 | 1.00x | 0.000 | 100.0% | 100.0% | 1.0000 | 1200.0 MB | 32.00b |
| W8A8 RTN | 30.77 | 1.08x | 0.085 | 89.2% | 99.0% | 0.9917 | 301.1 MB | 8.03b (1.99x FP16) |
| W4A8 RTN (g=64) | 40.27 | 1.42x | 0.364 | 69.0% | 94.2% | 0.9623 | 168.8 MB | 4.50b (3.56x FP16) |
| Naive 1.58b RTN | 1,087,207 | 38.2Kx | 10.639 | 0.1% | 1.1% | -0.1040 | 75.0 MB | 2.00b (8.00x FP16) |
| Nodus Legacy v2 | 10,383,418 | 365Kx | 12.890 | 0.0% | 0.3% | 0.0971 | 76.1 MB | 2.03b (7.89x FP16) |
| **Nodus v3 (g=64 + Calib)** | **170.25** | **5.99x** | **1.946** | **37.0%** | **61.1%** | **0.7853** | **93.8 MB** | **2.50b (6.40x FP16)** |
| **Nodus Salient+ (g=64 + %10)** | **158.30** | **5.57x** | **1.850** | **38.7%** | **62.2%** | **0.7949** | **102.4 MB** | **2.73b (5.86x FP16)** |

### 4.3. `Qwen/Qwen2.5-0.5B` (494.03M Parametre, QKV Bias = Evet, Vocab = 151,936)

| Yöntem | PPL | Δ FP32 | KL Div | Top-1 | Top-5 | Cosine | Lineer Boyut | Bit/Ağırlık (Sık.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 (Referans) | 29.73 | 1.00x | 0.000 | 100.0% | 100.0% | 1.0000 | 1365.1 MB | 32.00b |
| W8A8 RTN | 31.46 | 1.06x | 0.068 | 90.1% | 98.7% | 0.9901 | 342.5 MB | 8.03b (1.99x FP16) |
| W4A8 RTN (g=64) | 40.16 | 1.35x | 0.315 | 70.9% | 95.0% | 0.9579 | 192.1 MB | 4.50b (3.55x FP16) |
| Naive 1.58b RTN | 285,934 | 9.6Kx | 9.407 | 3.0% | 5.5% | 0.5135 | 85.4 MB | 2.00b (7.99x FP16) |
| Nodus Legacy v2 (Sentetik + Bias Yok) | 29,060,515 | 977Kx | 13.754 | 0.0% | 0.0% | -0.0293 | 86.5 MB | 2.03b (7.89x FP16) |
| **Nodus v3 (g=64 + Calib + Bias)** | **295.03** | **9.92x** | **2.509** | **32.0%** | **55.6%** | **0.6807** | **106.7 MB** | **2.50b (6.39x FP16)** |
| **Nodus Salient+ (g=64 + %10)** | 414.08 | 13.93x | 2.771 | **33.1%** | 55.2% | **0.7003** | 116.7 MB | 2.73b (5.85x FP16) |
| Ablation: v2 Per-Row (Bias Var, Real Calib) | 731.31 | 24.60x | 3.416 | 26.8% | 46.6% | 0.6730 | 86.6 MB | 2.03b (7.88x FP16) |
| Ablation: v3 (g=64, Bias Düşürülmüş) | 11,735,017 | 395Kx | 13.001 | 0.1% | 0.1% | 0.0085 | 106.6 MB | 2.50b (6.40x FP16) |
| Ablation: v3 (g=64 + LM Head 1.58b) | 313.24 | 10.54x | 2.569 | 30.2% | 54.3% | 0.6702 | 147.3 MB | 2.50b (6.40x FP16) |

---

## 5. Gömülü TinyML ve Gerçek C99 Sonuçları

- **6-Sınıf IMU MLP (`64->128->128->6`):** FP32 `%100.00` (`99.0 KB`), C99 `Nodus v3 (g=32)` `%100.00` (`10.44 KB`, `9.49x` sıkıştırma, SRAM `1,112 B`, `40.83 us/çıkış`, `|C99-Python| = 9.54e-7`).
- **16-Sınıf HDR Stress MLP (`64->128->128->16`, 48x kanal ölçek farkı):** FP32 `%100.00` (`104.0 KB`), `Naive 1.58b RTN` `%98.00`, `Nodus Legacy v2` **`%93.83`**, C99 `Nodus v3 (g=32 + Bias)` **`%100.00`** (`10.94 KB`, `9.51x`, SRAM `1,152 B`, `40.12 us/çıkış`, `|C99-Python| = 9.54e-7`).

---

## 6. Nodus Ne Zaman Kullanılmalı / Kullanılmamalı?

- **Güçle Önerilir:** QAT olmadan eğitilmiş gömülü MLP / sensör / robotik kontrol ağları (`Nodus v3 g=32` + C99 runtime ile sıfır kayıp, ~9.5x küçülme).
- **Sınırlı Fayda / Salient+ Önerilir:** QAT'sız 360M–0.5B arası bellek-kısıtlı LLM'lerde `Nodus v3 / Salient+` modelleri mutlak çöküşten (`10M–29M PPL`) kurtarıp olgusal yanıt ve sentaksı geri getirir; ancak kayıpsız sohbet/kod kalitesi gerekiyorsa `W4A8 (g=64)` (4.50b, PPL ~40) veya doğrudan **BitNet QAT eğitimi** tercih edilmelidir.
- **Önerilmez:** `<150M` çok küçük QAT'sız dil modellerinde saf 1.58-bit PTQ yüksek PPL artışı (`37.8 -> 264.6`) yaratır; ayrıca `150K+` sözlüklü modellerde `lm_head` asla 1.58-bite indirilmemelidir.
