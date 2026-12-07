## Faz 1: Matematik Çekirdeği (Dosya Okuma Yok, Sadece NumPy)
Model dosyalarına bulaşmadan önce çekirdek dönüşümün zekayı koruduğunu doğrula.

1. **`core/hadamard.py`**
   * `generate_hadamard(n)` ve `apply_hadamard_rotation(W, x)` fonksiyonlarını yaz.
   * **Test:** Rastgele bir `64x64` matris için $H \cdot H^T = I$ (birim matris) olduğunu ve $(W \cdot H) \cdot (H^T \cdot x) = W \cdot x$ eşitliğinin bozulmadığını doğrula.
2. **`core/gptq_ternary.py`**
   * `quantize_ternary_absmean(W)`, `quantize_activation_int8(x)` ve `evaluate_cosine_similarity(y_ref, y_approx)` fonksiyonlarını yaz.
   * **Test:** Giriş vektörüne yapay aykırı değer (outlier) ekle; Hadamard + 1.58-bit kuantalama sonrası Kosinüs Benzerliğinin **0.95 üzeri** çıktığını gör.

---

## Faz 2: Veri Yapısı (IR) ve Model Okuyucu
Matematik çalıştıktan sonra gerçek model dosyalarını belleğe alma katmanını kur.

3. **`frontend/ir.py`**
   * `TensorIR`, `LayerIR` ve `ModelIR` dataclass yapılarını oluştur.
4. **`frontend/loader.py`**
   * `config.json` ve `.safetensors` dosyasını okuyup sözlüğü (vocab) budayan `load_model_to_ir` fonksiyonunu yaz.
   * **Test:** Küçük bir açık kaynak model verip katman sayısını ve budanmış yeni parametre boyutunu terminale hatasız yazdır.

---

## Faz 3: 2-Bit Paketleyici ve Bit-Accurate Simülatör
Modeli donanım seviyesinde sıkıştırıp Python tarafında sağlamasını yap.

5. **`backend/bit_packer.py`**
   * 4 adet `{-1, 0, +1}` değerini tek `uint8` bayta sıkıştıran `pack_ternary_row` ve 64-bayt başlıklı `.nodus` dosyasını yazan `export_nodus_binary` fonksiyonlarını yaz.
6. **`simulator/bit_accurate.py`**
   * `.nodus` dosyasını diskten okuyup bit maskeleriyle açan `unpack_byte` ve çarpma olmadan toplama/çıkarma yapan `matmul_158_reference` fonksiyonunu yaz.
   * **Test:** Paketlenip tekrar açılan matrisin orijinal `W_q` ile %100 aynı olduğunu ve örnek bir vektör çarpımında Faz 1 ile birebir aynı sonucu verdiğini doğrula.

---

## Faz 4: Taşınabilir Saf C99 Motoru (MCU Çekirdeği)
Python'ı kapatıp sıfır bağımlılıklı C tarafına geç.

7. **`runtime_c/nodus_runtime.h`**
   * `__attribute__((packed))` ile 64-bayt `NodusHeader`, `NodusArena` ve `NodusModel` yapılarını tanımla.
8. **`runtime_c/nodus_runtime.c`**
   * `nodus_init` ve bit maskesiyle toplama/çıkarma yapan `nodus_matmul_158` fonksiyonlarını yaz (`malloc` kullanma).
   * **Test:** Bilgisayarında `gcc` ile derleyip Python `bit_accurate.py` ile aynı `.nodus` dosyasını ver; iki motorun ürettiği sayısal çıktıların virgülden sonraki hanesine kadar eşleştiğini doğrula.

---

## Faz 5: Statik Bellek Planlayıcı ve C Codegen
Tüm parçaları hedef mikrodenetleyici sınırlarına göre birleştir.

9. **`backend/memory_planner.py`**
   * Hedef MCU'nun `--sram` sınırına göre statik `tensor_arena` boyutunu ve tampon offset'lerini hesapla.
10. **`backend/c99_codegen.py`**
    * `.nodus` dosyasını MCU Flash belleğine gömülebilir `const uint8_t nodus_weights_flash[]` dizisi olarak `.h` dosyasına dök.
    * **Final Testi:** Üretilen `.h` dosyasını `runtime_c` ile birleştirip elindeki MCU'da (veya masaüstü C testinde) tek komutla derle ve çalıştır.