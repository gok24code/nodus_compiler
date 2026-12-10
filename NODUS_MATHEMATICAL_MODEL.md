# Nodus Compiler: Eğitim Sonrası 1.58-Bit Ternary Model Rehabilitasyonu, Matematiksel Modelleme ve Bağımsız C99 Mikrodenetleyici Derleyici Mimarisi

> **Belge Türü:** Akademik Araştırma-Geliştirme Makalesi, Matematiksel Modelleme ve Kod-Tabanlı Doğrulama Raporu  
> **Anahtar Kelimeler:** Eğitim Sonrası Kuantalama (PTQ), 1.58-Bit Ternary Ağlar, Hızlı Walsh-Hadamard Dönüşümü (FWHT), Hessian Tabanlı GPTQ, Çarpma-İçermeyen Çıkarım, TinyML, Freestanding C99, Statik SRAM Planlama.

---

## Özet (Abstract)

Önceden eğitilmiş yapay zeka modellerinin ve küçük dil modellerinin (SLM) bellek ve enerji kısıtlı mikrodenetleyicilerde (MCU) çalıştırılması; katı Flash/SRAM bütçeleri, donanım kayan nokta birimi (FPU) eksikliği ve 4-bit altındaki eğitim sonrası kuantalamada (PTQ) ortaya çıkan şiddetli doğruluk çöküşü nedeniyle temel bir mühendislik ve optimizasyon problemidir. Mevcut 1.58-bit ternary yaklaşımların çoğu (ör. BitNet b1.58) modellerin sıfırdan kuantalama farkındalığıyla (QAT) eğitilmesini zorunlu kılarken, standart PTQ yöntemleri (GPTQ, AWQ) ağırlık ve aktivasyon kanallarındaki aykırı değerler (outliers) nedeniyle 2-bit altında kararlılığını kaybetmektedir.

Bu çalışmada, QAT ile eğitilmemiş standart FP16/FP32 doğrusal projeksiyon katmanlarını yeniden eğitim gerektirmeden **1.58-bit ternary ($\{-1, 0, +1\}$)** uzayına rehabilite eden ve sıfır bağımlılıklı, `malloc` kullanmayan bağımsız (**freestanding**) **C99** koduna derleyen **Nodus Compiler** sisteminin bütünleşik matematiksel modeli, literatürdeki yeri, kaynak kod doğrulama denetimi ve deneysel ablasyon değerlendirmesi sunulmaktadır. Kuramsal analiz kapsamında; simetrik ternary skaler kuantalamanın kesin Gauss SQNR tavanı ($7.209\text{ dB}$), blok-diyagonal Sylvester Hadamard dönüşümünün (FWHT) $L_\infty$ aykırı değer sönümleme sınırı ve efektif INT8 çözünürlük kazancı ($\Delta B_{\text{eff}}$), Cholesky-Schur tümleyeni üzerinden bloklu Hessian-GPTQ güncellemesinin cebirsel özdeşliği, `int32_t` çarpma-içermeyen akümülatör taşma sınırı ($d_{\text{in}} \le 16\,909\,320$) ve 2-bit paketlemenin asimptotik $16\times$ Flash sıkıştırma modeli teoremlerle ispatlanmıştır.

10 bağımsız rastgele tohum üzerinde yürütülen kontrollü ablasyon deneyleri, şiddetli LLM-benzeri aykırı değerler (75x/55x aktivasyon, 18x ağırlık) altında FWHT'nin basıklığı $\kappa: 197.40 \to 2.97$ düzeyine indirgeyerek düz 1.58-bit RTN'nin $0.6590$ kosinüs benzerliğine ($0.36\text{ dB}$ SNR) çöktüğü noktada Nodus hattının **$0.9781 \pm 0.0037$** kosinüs benzerliği ve **$14.22 \pm 0.82\text{ dB}$** SNR ($+13.86\text{ dB}$ kazanç) sağladığını göstermektedir. Görülmemiş test kümesinde aşırı uyum boşluğu yalnızca $0.00017$ kosinüs olarak ölçülmüş; gerçek C99 `-std=c99 -ffreestanding` derlemesi sıfır uyarı ile tamamlanarak 4 farklı matris geometrisinde Python donanım simülatörü ile **`0.0` maksimum mutlak fark** (100% IEEE-754 bit eşleşmesi) doğrulanmıştır.

---

## 1. Giriş ve Problem Motivasyonu

Büyük ve küçük ölçekli Transformer modellerinin uç cihazlara (edge / IoT mikrodenetleyicileri: ESP32, STM32, RP2040, Cortex-M, RISC-V) indirilmesi, bulut gecikmesini ortadan kaldırmak, veri gizliliğini korumak ve milivat düzeyinde sürekli çıkarım sağlamak açısından kritik önem taşır [17, 18]. Ancak tipik bir mikrodenetleyici yalnızca birkaç yüz kilobayt SRAM ve birkaç megabayt Flash belleğe sahiptir; çoğu düşük maliyetli çekirdekte ise donanım kayan nokta çarpıcısı bulunmaz ya da çarpma-toplama (MAC) işlemleri enerji bütçesine baskın gelir [16].

Standart FP16/FP32 modellerin 8-bit (`W8A8`) veya 4-bit (`W4A16`) düzeyine sıkıştırılması olgunlaşmış olsa da [3, 5, 6], sıkıştırma sınırı **1.58-bit ternary ($\{-1, 0, +1\}$)** seviyesine indirildiğinde iki temel matematiksel engel ortaya çıkar:

1. **Ortaya Çıkan Kanal Aykırı Değerleri (Emergent Outliers):** Dettmers vd. [5] tarafından gösterildiği üzere, önceden eğitilmiş Transformer ağlarının belirli gizli boyutlarında genliği diğer kanalların $10\times$–$100\times$ katına ulaşan sistematik aykırı değerler oluşur. Tek bir skaler ölçek kullanıldığında bu kanallar hem ağırlıkların ternary kırpma aralığını hem de dinamik INT8 aktivasyon aralığını tekeline alarak normal kanalların çoğunu sıfıra çökerterek ağır bilgi kaybına ("brain damage") yol açar.
2. **İlişkili Çıktı Hatası Birikimi:** Her ağırlığı bağımsız yuvarlayan en-yakına-yuvarlama (RTN) yaklaşımı, yüksek özdeğerli giriş yönlerindeki hataları telafi edemez; katman çıktı hatası $\Delta y = (W - \hat{W}) x$ katlanarak büyür.

BitNet b1.58 [12] bu sorunu modelleri sıfırdan 1.58-bit QAT ile eğiterek çözmüş, ancak milyarlarca token ve yüksek GPU maliyeti gerektirmesi nedeniyle mevcut önceden eğitilmiş FP16/FP32 modellerin doğrudan dönüştürülmesine olanak tanımamıştır. Diğer yandan QuaRot [9] ve QuIP# [8] gibi ortogonal rotasyon temelli PTQ yöntemleri GPU çıkarımı (4-bit veya $E_8$ kafes kod kitaplı 2-bit) için tasarlanmış olup mikrodenetleyici kısıtlarını (sıfır `malloc`, çarpma-içermeyen tam sayı çekirdeği, bağımsız C99) doğrudan hedeflememektedir.

**Nodus Compiler**, bu boşluğu doldurmak üzere üç disiplinli bir derleyici yaklaşımı benimser: (i) aykırı değerleri $O(n \log b)$ maliyetle Gausslaştıran blok-diyagonal FWHT, (ii) ikinci derece Hessian duyarlılığıyla hata telafisi yapan 1.58-bit GPTQ + kapalı-form optimal $\gamma^*$ ölçek ince ayarı, ve (iii) 2-bit paketlenmiş ağırlıkları statik `NodusArena` belleği içinde donanım çarpması olmadan yürüten bit-doğru freestanding C99 çalışma zamanı.

---

## 2. İlgili Çalışmalar ve Akademik Kaynak Temelleri (Related Work)

Nodus Compiler'ın mimari ve matematiksel tasarımı, literatürdeki dört ana araştırma ekseninin kesişiminde konumlanmaktadır:

### 2.1. İkinci Derece (Hessian) Tabanlı Eğitim Sonrası Kuantalama

Ağırlık budama ve kuantalamada ikinci derece duyarlılık matrisinin (Hessian) kullanımı, Hassibi ve Stork'un *Optimal Brain Surgeon (OBS)* [1] çalışmasına dayanır. Frantar ve Alistarh [2], OBS çerçevesini katman bazlı yeniden kurulum problemine uyarlayarak *Optimal Brain Compression (OBQ)* yöntemini geliştirmiştir. Ardından Frantar vd. [3], ters Hessian'ın üst üçgen Cholesky faktörü ve tembel toplu güncellemeler (lazy batch updates) sayesinde algoritmayı milyar parametreli dil modellerine ölçekleyen **GPTQ** yöntemini sunmuştur. Benzer dönemde Lin vd. [4], aktivasyon büyüklüklerine göre kritik ağırlık kanallarının %1'lik dilimini ölçekleyerek koruyan **AWQ** yöntemini önermiştir.

**Nodus ile İlişki:** Nodus Compiler, [3]'teki Cholesky-Schur blok güncelleme mekanizmasını 1.58-bit ternary uzayına uyarlar; ancak Bölüm 5.2'deki ablasyon deneylerimizin kanıtladığı üzere, tek başına GPTQ'nun 1.58-bit'in dar `[-1, +1]` kırpma sınırında aykırı değerler altında kararsızlaştığını göstererek önüne ortogonal FWHT ön-koşullandırması ve arkasına kapalı-form $\gamma^*$ izdüşümü + monotoniklik güvencesi ekler.

### 2.2. Aykırı Değer (Outlier) Bastırma ve Ortogonal Rotasyon Yöntemleri

Transformer aktivasyonlarındaki sistematik aykırı değerler ilk kez *LLM.int8()* [5] çalışmasında karakterize edilmiş ve aykırı kanalların FP16 ayrıştırılmasıyla ele alınmıştır. Xiao vd. [6] (*SmoothQuant*), matematiksel eşdeğerlik taşıyan diyagonal bir kanal ölçekleme matrisiyle kuantalama zorluğunu aktivasyonlardan ağırlıklara aktararak norm katmanına füzyonlanabilen `W8A8` çıkarımını mümkün kılmıştır.

Daha yakın dönemde, aykırı değerleri kanal ölçeklemek yerine **ortogonal rotasyonlarla tüm kanallara eş-enerjili biçimde yayma** paradigması öne çıkmıştır: Chee vd. [7] (**QuIP**), ağırlık ve Hessian matrislerini rastgele ortogonal dönüşümlerle tutarsızlaştırarak (incoherence processing) teorik güvenceli 2-bit PTQ'yu göstermiştir. Tseng vd. [8] (**QuIP#**), bunu $O(n \log n)$ maliyetli rastgele Hadamard dönüşümü (RHT) ve $E_8$ kafes vektör kod kitaplarıyla hızlandırmıştır. Ashkboos vd. [9] (**QuaRot**), hesaplamadan bağımsız Hadamard rotasyonlarıyla ağırlık, aktivasyon ve KV-önbelleği dahil uçtan uca 4-bit aykırı-değersiz çıkarımı başarmıştır. Liu vd. [10] (**SpinQuant**), sabit Hadamard matrislerinin ötesine geçerek öğrenilmiş ortogonal rotasyon matrisleriyle 4-bit doğruluğunu daha da iyileştirmiştir.

**Nodus ile İlişki:** Nodus, [8] ve [9]'daki hızlı Hadamard tutarsızlaştırma ilkesini benimser; ancak GPU'ya özgü $E_8$ kod kitapları veya 4-bit tensör çekirdekleri yerine, $2$'nin kuvveti olmayan boyutları da destekleyen **blok-diyagonal Sylvester FWHT**'yi doğrudan mikrodenetleyiciye uygun 1.58-bit ternary + INT8 aktivasyon hattına gömer ve opsiyonel SmoothQuant [6] kanal dengelemesini destekler.

### 2.3. Ultra-Düşük Bitli (1-Bit / 1.58-Bit Ternary) Ağlar ve Klasik Kuantalama Kuramı

Skaler minimum ortalama karesel hata (MMSE) kuantalayıcılarının sabit-nokta teorisi Max [19] ve Lloyd [20] tarafından kurulmuştur. Sinir ağlarında ağırlıkların $\{-1, 0, +1\}$ kümesine kısıtlanması Li vd. [11] (*Ternary Weight Networks — TWN*) ile $16\times$ sıkıştırma ve çarpma azaltımı hedefiyle tanıtılmıştır. Dil modelleri ölçeğinde Ma vd. [12] (**BitNet b1.58**), 1.58-bit ternary ağırlıkların tam hassasiyetli FP16 modellerle eşdeğer ölçeklenme yasaları sergilediğini ve matris çarpımının yalnızca tam sayı toplama/çıkarma işlemlerine indirgenebileceğini kanıtlamış; Wang vd. [13] (`bitnet.cpp`) CPU üzerinde yüksek hızlı 1-bit çıkarım çekirdeklerini sunmuştur. Yeniden eğitim gerektirmeyen ultra-düşük bitli PTQ tarafında ise Shang vd. [14] (**PB-LLM**) ve Huang vd. [15] (**BiLLM**), kritik ağırlıkları yüksek hassasiyette veya artık (residual) ikili terimlerle koruyarak 1–2 bit sınırlarını zorlamıştır.

**Nodus ile İlişki:** BitNet b1.58 [12] sıfırdan QAT gerektirirken, BiLLM [15] düzensiz bit maskeleri ve artık dallanmaları nedeniyle MCU üzerinde karmaşık bellek erişimi doğurur. Nodus, yeniden eğitim gerektirmeden (PTQ) **tekdüze 2-bit satır-bazlı paketleme** ve **katman başına tek skaler $\gamma$** kullanarak BitNet'in çarpma-içermeyen tam sayı toplama/çıkarma donanım avantajını standart FP16/FP32 modellere taşır.

### 2.4. Mikrodenetleyici (TinyML) Çalışma Zamanları ve Statik Bellek Derleyicileri

Gömülü sinir ağı çıkarımında Lai vd. [16] (**CMSIS-NN**) Arm Cortex-M için el-iyileştirmeli sabit-nokta çekirdekler sunmuş; Lin vd. [17] (**MCUNet / TinyEngine**) sistem-algoritma ortak tasarımıyla IoT cihazlarında statik bellek optimizasyonunu göstermiştir. David vd. [18] (**TensorFlow Lite Micro — TFLM**), dinamik bellek tahsisi (`malloc`) ve işletim sistemi çağrısı olmayan `tensor_arena` paradigmasını endüstri standardı haline getirmiştir.

**Nodus ile İlişki:** Nodus Compiler, TFLM'nin `malloc`-free statik arena prensibini [18] benimser ancak C++17 çalışma zamanı yerine yalnızca `<stdint.h>` ve `<stddef.h>` kullanan saf **freestanding C99** üretir, 8-bit MAC yerine 1.58-bit toplama/çıkarma çekirdeği kullanır ve C99 çıktısının Python referans simülatörüyle IEEE-754 bit-düzeyinde eşdeğerliğini garanti eder.

### 2.5. Literatürdeki Yöntemlerle Karşılaştırmalı Konumlandırma Matrisi

| Özellik / Boyut | FP16 / FP32 | TFLM [18] | SmoothQuant [6] | GPTQ [3] | BitNet b1.58 [12, 13] | QuaRot / QuIP# [8, 9] | BiLLM [15] | **Nodus Compiler (Bu Çalışma)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eğitim İhtiyacı** | Tam eğitim | PTQ / QAT | PTQ | PTQ | **QAT (Sıfırdan)** | PTQ | PTQ | **PTQ (Eğitim gerektirmez)** |
| **Ağırlık / Aktivasyon** | W16A16 / W32 | W8A8 | W8A8 | W4A16 / W3A16 | W1.58A8 | W4A4 / W2A16 | ~W1.08A16 | **W1.58A8** (2-bit paketli) |
| **FP32'ye Göre Sıkıştırma** | $1\times$–$2\times$ | $4\times$ | $4\times$ | $8\times$–$10.7\times$ | $16\times$–$20\times$ | $8\times$–$16\times$ | $\sim 29\times$ | **$\approx 16\times$ (32B hizalı)** |
| **Aykırı Değer Stratejisi** | Yok | Kırpma | Norm füzyonu | Hessian telafi | QAT bastırma | Hadamard / $E_8$ | Salient maske | **Blok FWHT + Hessian GPTQ** |
| **MatMul Donanım Çarpması** | FP MAC | INT8 MAC | INT8 MAC | Dequant+MAC | **Yok (+ / -)** | FP / LUT MAC | Karma bit | **Yok (`int32` + / -)** |
| **Hedef Donanım** | GPU / CPU | MCU (C++17) | GPU | GPU | GPU / CPU | GPU | GPU | **Freestanding C99 MCU** |
| **Heap (`malloc`) / Bağımlılık** | Var / Yüksek | Yok / C++17 | Var / PyTorch | Var / PyTorch | Var / C++ | Var / CUDA | Var / PyTorch | **Sıfır (`libc` yok, `malloc` yok)** |
| **Bit-Doğru Simülatör Eşliği** | — | Kısmi | Yok | Yok | Kısmi | Yok | Yok | **Var (Maks. fark `0.0`, IEEE-754)** |

---

## 3. Projenin Bütünleşik Matematiksel Modeli

### 3.1. Uçtan Uca Operatör Bileşimi ve Optimizasyon Problemi

Bir doğrusal katman, ağırlık matrisi $W \in \mathbb{R}^{m \times n}$ ($m = d_{\text{out}}$, $n = d_{\text{in}}$) ve kalibrasyon aktivasyon matrisi $X \in \mathbb{R}^{N \times n}$ ($N$ örnek) ile tanımlansın. Tam hassasiyetli katman çıktısı $Y = X W^T \in \mathbb{R}^{N \times m}$ biçimindedir. Nodus Compiler, her katmanı tek bir pozitif skaler ölçek $\gamma \in \mathbb{R}_{>0}$, bir ternary ağırlık matrisi $W_q \in \{-1, 0, +1\}^{m \times n}$ ve bir blok-diyagonal ortonormal Hadamard operatörü $H_b \in \mathbb{R}^{n \times n}$ üçlüsüne $(\gamma, W_q, H_b)$ eşler.

Çıkarım anında her giriş vektörü $x \in \mathbb{R}^n$ için donanım çıkarım operatörü $\mathcal{F}_{\text{MCU}}$:

$$\mathcal{F}_{\text{MCU}}(x; W_q, \gamma, H_b) = \gamma \cdot s_x(H_b x) \cdot \left( W_q \, \mathcal{Q}_{A8}(H_b x) \right)$$

şeklindedir; burada $\mathcal{Q}_{A8}: \mathbb{R}^n \to \{-127, \dots, 127\}^n$ dinamik simetrik INT8 aktivasyon kuantalamasıdır. Nodus rehabilitasyon hattı, aşağıdaki karma-tam-sayılı (mixed-integer) çıktı yeniden kurulum optimizasyon probleminin analitik + ikinci derece ardışık çözümünü gerçekleştirir:

$$\min_{\substack{W_q \in \{-1, 0, +1\}^{m \times n} \\ \gamma > 0}} \left\| X W^T - \gamma \, \widehat{X}_{\text{rot}} W_q^T \right\|_F^2, \qquad \widehat{X}_{\text{rot}} = \operatorname{diag}(s_x) \, \mathcal{Q}_{A8}(X H_b^T)$$

---

### 3.2. Skaler 1.58-Bit Kuantalama, Optimal Karar Sınırları ve Gauss SQNR Üst Sınırı

**Teorem 1 (Simetrik Ternary Optimal Karar Sınırı ve Lloyd-Max Sabit Noktası).**  
Sabit bir ölçek $\gamma > 0$ için her ağırlık $w \in \mathbb{R}$'nin $\{-1, 0, +1\}$ kümesine $L_2$-optimal eşlemesi:

$$q^*(w; \gamma) = \arg\min_{q \in \{-1, 0, +1\}} (w - \gamma q)^2 = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{\gamma}\right), -1, +1\right)$$

biçimindedir ve optimal eşik noktaları kesin olarak $\pm \tau = \pm \gamma / 2$'dir. Sabit $Q \in \{-1, 0, +1\}^{m \times n}$ ($Q \neq 0$) verildiğinde Frobenius karesel hatası $J(\gamma) = \|W - \gamma Q\|_F^2$'nin tekil global minimumu:

$$\gamma^* = \frac{\langle W, Q \rangle_F}{\|Q\|_F^2} = \frac{\sum_{i,j} W_{ij} Q_{ij}}{\sum_{i,j} Q_{ij}^2}$$

olarak elde edilir.

**İspat.**  
1. $|w - \gamma \cdot 1|^2 \le |w - 0|^2 \iff w^2 - 2\gamma w + \gamma^2 \le w^2 \iff w \ge \gamma / 2$. Simetriden $w \le -\gamma/2$ için $q^* = -1$ ve $|w| < \gamma/2$ için $q^* = 0$ bulunur. Bu parçalı fonksiyon, yarı-tam sayı sınırları haricinde $\operatorname{clip}(\operatorname{round}(w/\gamma), -1, +1)$ ile özdeştir.
2. $J(\gamma) = \|W\|_F^2 - 2\gamma \langle W, Q \rangle_F + \gamma^2 \|Q\|_F^2$ fonksiyonu $\gamma$'da kesin dışbükeydir ($\frac{d^2 J}{d\gamma^2} = 2\|Q\|_F^2 > 0$). Birinci türev sıfırlanırsa $\frac{dJ}{d\gamma} = -2\langle W, Q\rangle_F + 2\gamma \|Q\|_F^2 = 0 \implies \gamma^* = \langle W, Q \rangle_F / \|Q\|_F^2$. $\blacksquare$

#### Analitik Gauss ($Z \sim \mathcal{N}(0, 1)$) Referans Sınırları

Ağırlıkların $Z \sim \mathcal{N}(0, 1)$ dağılımına sahip olduğu (ya da Hadamard dönüşümü sonrası Gausslaştığı) durumda $\phi(t) = \frac{1}{\sqrt{2\pi}} e^{-t^2/2}$ ve $\Phi(t) = \int_{-\infty}^t \phi(u)\,du$ olmak üzere $\tau = \gamma/2$ eşiğinde sıfır olmayan olasılık $p_{\neq 0} = 2(1 - \Phi(\tau))$, beklenen karesel hata ve kosinüs benzerliği kapalı formda şudur:

$$\operatorname{MSE}(\gamma) = \mathbb{E}\!\left[(Z - \gamma Q)^2\right] = 1 - 4\gamma \phi\!\left(\frac{\gamma}{2}\right) + 2\gamma^2 \left(1 - \Phi\!\left(\frac{\gamma}{2}\right)\right)$$

$$\operatorname{SQNR}(\gamma) = 10 \log_{10}\!\left(\frac{1}{\operatorname{MSE}(\gamma)}\right), \qquad \mathbb{E}[\cos(Z, \gamma Q)] = \frac{2\phi(\gamma/2)}{\sqrt{2(1 - \Phi(\gamma/2))}}$$

Lloyd-Max sabit nokta koşulu [19, 20] $\gamma^* = \mathbb{E}[|Z| \mid |Z| \ge \gamma^*/2] = \frac{\phi(\gamma^*/2)}{1 - \Phi(\gamma^*/2)}$ sayısal olarak çözüldüğünde aşağıdaki **kesin teorik sınırlar** elde edilir ve Bölüm 5.2 Rejim A deney sonuçlarıyla 3 anlamlı basamağa kadar örtüşür:

| Skaler Ternary Ölçek Stratejisi | $\gamma / \sigma$ | Eşik $\tau / \sigma$ | Seyreklik ($p_0$) | Shannon Entropisi $H(Q)$ | Teorik $\operatorname{SQNR}$ | Ampirik Rejim A SNR | Teorik $\mathbb{E}[\cos]$ | Ampirik Rejim A Cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AbsMean (BitNet / RTN)** | $\sqrt{2/\pi} \approx 0.7979$ | $0.3989$ | $31.01\%$ | $1.5832\text{ bit}$ | $5.794\text{ dB}$ | $5.804 \pm 0.066\text{ dB}$ | $0.8871$ | $0.8869 \pm 0.0022$ |
| **Lloyd-Max Sabit Nokta (Nodus Başlangıç)** | **$1.2240$** | **$0.6120$** | **$45.95\%$** | **$1.5358\text{ bit}$** | **$7.209\text{ dB}$** | **$7.225 \pm 0.072\text{ dB}$** | **$0.8999$** | **$0.8998 \pm 0.0017$** |
| **Nodus GPTQ (Kovaryans Telafili)** | Uyarlamalı | — | $44.56\%$ | — | *Skaler sınırı aşar* | **$8.210 \pm 0.053\text{ dB}$** | *Skaler sınırı aşar* | **$0.9204 \pm 0.0010$** |

> **Kuramsal Çıkarım:** Bağımsız skaler kuantalama i.i.d. Gauss ağırlıklarda kuramsal olarak **$7.209\text{ dB}$** SQNR üst sınırını aşamaz. Nodus'un Hessian tabanlı GPTQ adımı, örnek kovaryansındaki sütunlar arası korelasyonları kullanarak bu skaler tavanı **$+1.00\text{ dB}$** yukarı kırar.

---

### 3.3. SmoothQuant Kanal Dengelemesi ve FWHT Etkileşimi

Giriş kanalı $j \in \{1, \dots, n\}$ için diyagonal ölçek matrisi $D_s = \operatorname{diag}(s_1, \dots, s_n)$ [6]:

$$s_j = \operatorname{clip}\!\left(\frac{\max(\max_k |X_{k,j}|, \varepsilon)^\alpha}{\max(\max_i |W_{i,j}|, \varepsilon)^{1-\alpha}},\; 10^{-4},\; 10^4\right), \qquad \alpha \in [0, 1],\;\varepsilon = 10^{-5}$$

**Önerme 2 (Çarpım Değişmezliği ve FWHT Etkileşimi).**  
$W' = W D_s$ ve $X' = X D_s^{-1}$ dönüşümü altında $X'(W')^T = X D_s^{-1} D_s W^T = X W^T$ özdeşliği tam olarak korunur. Ancak hem $X$ hem $W$ aynı kanalda $k_X \gg k_W > 1$ büyüklüğünde aykırı değer taşıdığında ve akabinde FWHT uygulanacaksa, $D_s$ aktivasyon zirvesini $s_j \propto k_X^\alpha / k_W^{1-\alpha}$ oranında ağırlık sütununa aktararak FWHT sonrası toplam ağırlık varyansını yükseltir ve ternary kırpma kaybını artırır (Bölüm 5.2 Rejim B'de $22.56\text{ dB} \to 17.22\text{ dB}$ düşüş). Bu nedenle FWHT aktifken SmoothQuant'ın varsayılan olarak kapalı tutulması matematiksel olarak optimaldir.

---

### 3.4. Blok-Diyagonal Hadamard Rotasyonu (FWHT) ve Aykırı Değer Yayılım Teoremi

Sylvester inşasıyla $b = 2^k$ boyutlu ortonormal Hadamard matrisi:

$$H_1 = [1], \qquad H_{2m} = \frac{1}{\sqrt{2}}\begin{bmatrix} H_m & H_m \\ H_m & -H_m \end{bmatrix}, \qquad H_b^T = H_b, \qquad H_b H_b^T = I_b$$

Keyfi $n$ boyutu için $b \mid n$ ve $b = 2^k$ olacak biçimde blok-diyagonal operatör $H_{\text{blk}} = I_{n/b} \otimes H_b$ tanımlanır.

**Teorem 3 (Ortogonal Değişmezlik, $L_\infty$ Zirve Sönümleme ve 2-Adik Blok Seçimi).**
1. **Tam Çıktı Değişmezliği:** $H_{\text{blk}}^T H_{\text{blk}} = (I_{n/b} \otimes H_b^T)(I_{n/b} \otimes H_b) = I_n$ olduğundan:
   $$(W H_{\text{blk}})(H_{\text{blk}}^T x) = W x \quad \text{ve} \quad (X H_{\text{blk}})(W H_{\text{blk}})^T = X W^T$$
2. **Koherens Alt Sınırı ve Efektif INT8 Bit Kazancı:** $H_b$'nin tüm elemanları $\pm 1/\sqrt{b}$ olduğundan matris koherensi $\mu(H_b) = \max_{i,j}|(H_b)_{ij}| = 1/\sqrt{b}$ ile tüm ortogonal matrisler arasındaki teorik alt sınırı tutturur [7, 8]. $k$-ıncı kanalda $M$ genlikli aykırı değer taşıyan $x = M e_k + z$ vektörünün dönüşüm sonrası aykırı bileşen genliği $\|H_b (M e_k)\|_\infty = |M| / \sqrt{b}$ değerine iner. Eşzamanlı olarak dinamik INT8 aktivasyon kuantalamasının efektif çözünürlük kazancı (ENOB artışı):
   $$\Delta B_{\text{eff}} = \log_2\!\left(\frac{\operatorname{CF}(X)}{\operatorname{CF}(X H_{\text{blk}})}\right) \text{ bit}$$
   şeklindedir. Rejim C'de $\operatorname{CF}: 9.90 \to 1.68$ düşüşü tek başına **$\Delta B_{\text{eff}} \approx 2.56\text{ efektif bit}$** INT8 aktivasyon çözünürlüğü kazandırır.
3. **2-Adik Değerleme:** İkili tümleyende `dim & -dim` işlemi kesin olarak $2^{v_2(n)}$ değerini ($n$'i bölen en büyük $2$'nin kuvvetini) $O(1)$ sürede üretir (`nodus_math/core/hadamard.py`, satır 20).
4. **Asimptotik İşlem Maliyeti Oranı:** $b$-noktalı FWHT kelebek ağı $n \log_2 b$ kayan nokta toplama/çıkarma ve $n$ skaler çarpım gerektirir. Matris çarpımının $m \cdot n$ işlemine oranı:
   $$\rho_{\text{FWHT}} = \frac{n \log_2 b}{m \cdot n} = \frac{\log_2 b}{m}$$
   olup $b=128$, $m=512$ için $\rho_{\text{FWHT}} = 1.37\%$, $m=4864$ için yalnızca $0.14\%$'tür.

---

### 3.5. Hessian Tabanlı GPTQ Hata Telafisi ve Cholesky-Schur Eşdeğerliği

Döndürülmüş uzayda ($W \leftarrow W H_{\text{blk}}$, $X \leftarrow X H_{\text{blk}}$) her satır $w \in \mathbb{R}^n$ aynı ikinci derece amaç fonksiyonunu paylaşır:

$$\mathcal{L}(\hat{w}) = \frac{1}{N} \|X w - X \hat{w}\|_2^2 = \frac{1}{2} (\hat{w} - w)^T H (\hat{w} - w), \qquad H = \frac{2}{N} X^T X \succeq 0$$

Ölü kanallar ($H_{jj} \le 10^{-12}$) etkisizleştirildikten sonra uyarlamalı Tikhonov sönümlemesi uygulanır:

$$\widetilde{H}_k = H + \lambda_k I_n, \qquad \lambda_k = 10^k \cdot \max\!\left(\text{damp} \cdot \frac{\operatorname{tr}(H)}{n},\; 10^{-6}\right), \quad k \in \{0, 1, \dots, 5\}$$

$\widetilde{H}_k \succ 0$ için ters Hessian'ın üst üçgen Cholesky faktörü $U \in \mathbb{R}^{n \times n}$ ($U^T U = \widetilde{H}_k^{-1}$, $U_{ij} = 0\;\forall i > j$) hesaplanır (`nodus_math/core/gptq_ternary.py`, satır 195–201).

**Teorem 4 (Cholesky-Schur Tümleyeni ve Bloklu GPTQ Özdeşliği).**  
Sütun $j$'nin $w_j \to \gamma q_j$ biçiminde kuantalanmasıyla oluşan $\Delta w_j = \gamma q_j - w_j$ kısıtı altında, kalan sütunlar $F = \{j+1, \dots, n\}$ için ikinci derece çıktı kaybını $\frac{1}{2} \Delta w^T \widetilde{H} \Delta w$ minimize eden optimal telafi vektörü $\Delta w_F^*$ ve güncellenmiş ters Hessian Schur tümleyeni, ön-hesaplanmış $U$ faktörü cinsinden tam olarak şöyledir:

$$\delta_j = \frac{w_j - \gamma q_j}{U_{jj}}, \qquad \Delta w_F^* = -\delta_j \, U_{j, F}, \qquad \left(\widetilde{H}_{F, F}\right)^{-1} = U_{F, F}^T U_{F, F}$$

**İspat.**  
1. **Lagrange Çözümü (OBS [1]):** $\Lambda(\Delta w, \nu) = \frac{1}{2}\Delta w^T \widetilde{H} \Delta w + \nu (e_j^T \Delta w - (\gamma q_j - w_j))$ durağanlık koşulu $\Delta w = -\nu \widetilde{H}^{-1} e_j$ verir. Kısıta yerleştirildiğinde $\nu = \frac{w_j - \gamma q_j}{(\widetilde{H}^{-1})_{jj}}$ ve dolayısıyla $\Delta w^* = -\frac{w_j - \gamma q_j}{(\widetilde{H}^{-1})_{jj}} (\widetilde{H}^{-1})_{:, j}$ bulunur.
2. **Cholesky Özdeşliği:** $U^T U = \widetilde{H}^{-1}$ ve $U$ üst üçgen ($U_{r, c} = 0\;\forall r > c$) olduğundan ilk sütun ($j=0$) için $(\widetilde{H}^{-1})_{0, 0} = U_{0, 0}^2$ ve $(\widetilde{H}^{-1})_{0, F} = U_{0, 0} U_{0, F}$ sağlanır; yerine yazılırsa $\Delta w_F^* = -\frac{w_0 - \gamma q_0}{U_{0,0}} U_{0, F} = -\delta_0 U_{0, F}$ elde edilir.
3. **Schur Tümleyeni İndüksiyonu:** Sütun $0$ sabitlendikten sonra kalan değişkenlerin etkin ters Hessian'ı:
   $$\left(\widetilde{H}_{F,F}\right)^{-1} = \left(\widetilde{H}^{-1}\right)_{F,F} - \frac{(\widetilde{H}^{-1})_{F,0} (\widetilde{H}^{-1})_{0,F}}{(\widetilde{H}^{-1})_{0,0}} = \left(U_{0,F}^T U_{0,F} + U_{F,F}^T U_{F,F}\right) - \frac{U_{0,0}^2 U_{0,F}^T U_{0,F}}{U_{0,0}^2} = U_{F,F}^T U_{F,F}$$
   İndüksiyonla kalan alt-matrisin üst Cholesky faktörü ters alma işlemi yenilenmeden doğrudan $U_{j:, j:}$ olarak kalır. $B = 128$ genişlikli bloklarda $E_{\text{blk}} = [\delta_{s}, \dots, \delta_{e-1}] \in \mathbb{R}^{m \times B}$ biriktirilip $W_{:, e:} \leftarrow W_{:, e:} - E_{\text{blk}} U_{s:e, e:}$ şeklinde tek bir BLAS-3 matris çarpımıyla uygulanır. $\blacksquare$

#### Kapalı-Form Çıktı Ölçeği İnce Ayarı

$W_q \in \{-1, 0, +1\}^{m \times n}$ kesinleştikten sonra, aktivasyon-ağırlıklı karesel çıktı hatasının $\|X W^T - \gamma X W_q^T\|_F^2$ tekil global minimumu olan dik izdüşüm ölçeği:

$$\gamma^* = \frac{\langle X W^T,\; X W_q^T \rangle_F}{\|X W_q^T\|_F^2}$$

olarak güncellenir (`nodus_math/core/gptq_ternary.py`, satır 326–334).

---

### 3.6. Dinamik INT8 Aktivasyon, Çarpma-İçermeyen Akümülatör ve Taşma Sınırı

**Teorem 5 (Tam Sayı Akümülatör Taşma Sınırı ve Çift-Yönlü Hata Ayrışımı).**  
Her giriş vektörü $x \in \mathbb{R}^n$ için $s_x = (\max_j |x_j| + 10^{-8}) / 127$ ve $x_{q,j} = \operatorname{clip}(\operatorname{round}(x_j / s_x), -127, +127) \in \mathbb{Z} \cap [-127, 127]$ olmak üzere C99 çekirdeği (`runtime_c/nodus_runtime.c`, satır 187–253):

$$\text{acc}_i = \sum_{j:\, w_{ij}=+1} x_{q,j} - \sum_{j:\, w_{ij}=-1} x_{q,j} \in \mathbb{Z}_{32}, \qquad \hat{y}_i = \text{acc}_i \cdot (\gamma \cdot s_x)$$

hesaplar.
1. **Kesin Taşma (Overflow) Sınırı:** $|\text{acc}_i| \le \sum_{j=1}^n |w_{ij}| \cdot |x_{q,j}| \le 127 \, n$. İşaretli 32-bit tam sayı sınırının ($2^{31} - 1 = 2\,147\,483\,647$) aşılmaması için gerek ve yeter koşul:
   $$n = d_{\text{in}} \le \left\lfloor \frac{2^{31} - 1}{127} \right\rfloor = 16\,909\,320$$
   Mevcut tüm Transformer gizli boyutları ($n \le 65\,536$) bu sınırın $250\times$ altındadır.
2. **Çift-Yönlü Hata Ayrışımı:** $\Delta W = W - \gamma W_q$ ve $\Delta x = x - s_x x_q$ için çıktı hatası:
   $$y - \hat{y} = W x - \gamma W_q (s_x x_q) = \underbrace{(\Delta W)\, x}_{\text{Ağırlık hatası}} + \underbrace{(\gamma W_q)\, (\Delta x)}_{\text{INT8 aktivasyon hatası}}$$
   Uniform INT8 yuvarlama hatasının bileşen başı varyansı $\operatorname{Var}(\Delta x_j) \approx \frac{s_x^2}{12} = \frac{\|x\|_\infty^2}{12 \cdot 127^2}$ olup doğrudan $\|x\|_\infty^2$'ye orantılıdır. Hadamard dönüşümü $\|x\|_\infty$'i crest factor oranında ($\approx 5.9\times$) küçülttüğü için **aktivasyon kuantalama gürültüsü gücünü $\approx 34.6\times$ ($+15.4\text{ dB}$)** azaltır.

---

### 3.7. Bilgi Kuramı, 2-Bit Paketleme ve Statik Bellek (Flash / SRAM) Modeli

* **Bilgi-Kuramsal Verimlilik:** Üç simgeli eş-olasılıklı kaynağın entropisi $\log_2(3) \approx 1.58496\text{ bit/ağırlık}$ (Lloyd-Max Gauss ağırlıklarda $p_0 \approx 0.4595$ nedeniyle $H(Q) = 1.5358\text{ bit/ağırlık}$). Nodus'un satır-bazlı 2-bit paketlemesi (`0 -> 00`, `+1 -> 01`, `-1 -> 10`, `11` rezerve) $2.00\text{ bit/ağırlık}$ kullanır ve $\eta_{\text{pack}} = \frac{\log_2(3)}{2} \approx 79.25\%$ verimlilikle dallanmasız bit kaydırma/maskeleme (`>> 2`, `& 0x03`) hızını sunar.
* **Kesin `.nodus` v1 Flash Boyut Formülü:** $L$ doğrusal katman için (`backend/bit_packer.py`, satır 100–165):
  $$S_{\text{Flash}} = \operatorname{align}_{32}\!\left(64 + 4L + 16L\right) + \sum_{\ell=1}^{L} \operatorname{align}_{32}\!\left(m_\ell \cdot \left\lceil \frac{n_\ell}{4} \right\rceil\right)$$
  Toplam parametre sayısı $P = \sum_{\ell=1}^L m_\ell n_\ell \to \infty$ iken sıkıştırma oranları FP32'ye göre **$16\times$**, FP16'ya göre **$8\times$** sınırına yakınsar.
* **Kesin Statik SRAM Bellek Modeli:** `NodusArena` (`backend/memory_planner.py`, satır 19–25) ve katman çalışma tamponu birlikte:
  $$S_{\text{Arena}} = 8\,d + 4\,d_{\text{hid}} + \operatorname{align}_4(d) + 4\,V_{\text{pruned}}, \qquad S_{\text{Peak}} = S_{\text{Arena}} + \underbrace{4\,d_{\max} + \operatorname{align}_4(d_{\max})}_{\text{katman scratch tamponu}}$$

---

## 4. Sistem Mimarisi ve `technics.md` Kod-Tabanlı Doğrulama Denetimi

### 4.1. Yürütülen Otomatik ve Donanım-Düzeyi Doğrulama Kontrolleri

| Doğrulama Testi | Yürütülen Komut / Yöntem | Sonuç |
| :--- | :--- | :--- |
| **Birim ve Uçtan Uca Test Süiti** | `unittest discover -s tests -v` (`tests/test_nodus_compiler.py`) | **13 / 13 BAŞARILI** (`0.713 s`) |
| **Freestanding C99 Derleme** | `cc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding -c runtime_c/nodus_runtime.c` | **0 Hata, 0 Uyarı** (exit code `0`) |
| **İkili Başlık Boyut Garantisi** | C99 derleme-zamanı boyut denetimi (`runtime_c/nodus_runtime.h`, satır 43–44) | `sizeof(NodusHeader)==64`, `sizeof(NodusLayerDesc)==16` |
| **C99 vs. Python Bit-Doğruluk** | 4 farklı geometri (`64x128`, `96x192`, `67x53`, `256x256`) üzerinde yerel `cc` çıktısı vs. `NodusSimulator` | **Maks. Fark = `0.0`** (4/4 durumda **100% IEEE-754 bit eşleşmesi**) |

### 4.2. `technics.md` İddia Bazlı Doğrulama Matrisi

| `technics.md` Bölümü ve İddiası | İlgili Modül / Satır | Durum | Doğrulama Notu |
| :--- | :--- | :---: | :--- |
| `.safetensors` (FP32/FP16/BF16/I8–I64) saf NumPy fallback okuyucu | `frontend/loader.py` (12–90) | ✅ Doğrulandı | Ek olarak `F64`, `U8` ve `BOOL` tiplerini de destekler. |
| `.onnx` (`Gemm` `transB`, `MatMul`) saf Python protobuf okuyucu | `frontend/loader.py` (152–347, 552–594) | ✅ Doğrulandı | `onnx` kurulu değilse `ModelProto -> GraphProto` doğrudan ayrıştırılır. |
| Sözlük budama (`max_vocab` ve `keep_token_ids`) | `frontend/loader.py` (354–378, 444–468) | ⚠️ Nüanslı | `ModelIR` ve SRAM `logits` planında aktif; `embed_tokens`/`lm_head` `.nodus` ağırlık bloklarına henüz serileştirilmez (§4.3.5). |
| AbsMean & Lloyd-Max optimal $\gamma$ yinelemesi | `nodus_math/core/gptq_ternary.py` (32–43, 156–177) | ✅ Doğrulandı | Maksimum 5 yineleme, göreli tolerans $10^{-6}$, başlangıç $\gamma^{(0)} = \operatorname{mean}(|W|)$. |
| SmoothQuant kanal dengelemesi (opsiyonel) | `nodus_math/core/gptq_ternary.py` (115–153) | ⚠️ Nüanslı | Varsayılan `False`; `.nodus` ikilisine kaydedilmez, önceki Norm katmanına çevrimdışı füzyon varsayar (§4.3.1). |
| $O(n \log b)$ blok-diyagonal FWHT ve en büyük $2^k$ bölen | `hadamard.py` (9–85), `gptq_ternary.py` (419–434) | ⚠️ Nüanslı | Otomatik modda blok boyutu `128` ile sınırlanır (yalnızca $d_{\text{in}}=2^k \le 256$ için tam blok seçilir; §4.3.2). |
| Hessian GPTQ ($H = \frac{2}{N}X^TX + \lambda I$, $U^T U = H^{-1}$, blok 128) | `nodus_math/core/gptq_ternary.py` (180–323) | ✅ Doğrulandı | Cholesky-Schur cebiri birebir doğru; 6 kademeli $10\times$ uyarlamalı sönümleme + diyagonal geri dönüş mevcut. |
| Monotoniklik güvencesi (GPTQ vs. RTN) | `nodus_math/core/gptq_ternary.py` (348–363) | ⚠️ Nüanslı | Kıyaslama AbsMean RTN + $\gamma^*$ ile yapılır; Lloyd-Max RTN + $\gamma^*$ ile yapılmaz (§4.3.3). |
| Kapalı-form optimal $\gamma^*$ ince ayarı | `nodus_math/core/gptq_ternary.py` (326–341) | ✅ Doğrulandı | $\gamma^* = \langle XW^T, XW_q^T\rangle_F / \|XW_q^T\|_F^2$ birebir uygulanır. |
| 50x–75x outlier altında RTN `<0.85` $\to$ Nodus `>0.95` ve `+10 dB` SNR | Deney Rejim C (§5.2) | ✅ Doğrulandı | 10 tohum ortalaması: RTN $0.6590$ ($0.36\text{ dB}$) $\to$ Nodus **$0.9781$** (**$14.22\text{ dB}$**, **$+13.86\text{ dB}$** kazanç). |
| `int32_t` taşma sınırı $d_{\text{in}} > 16\,000\,000$ | `runtime_c/nodus_runtime.c` (200–251) | ✅ Doğrulandı | Kesin sınır $\lfloor(2^{31}-1)/127\rfloor = 16\,909\,320$ (Teorem 5). |
| 2-bit paketleme, teorik `16x` sıkıştırma, 32B hizalı `.nodus` v1 | `backend/bit_packer.py` (14–174) | ✅ Doğrulandı | Büyük modellerde gerçek oran `15.99x`'e yakınsar (§5.4). |
| Statik 4B hizalı `NodusArena` (`malloc`-free) | `memory_planner.py` (10–56), `nodus_runtime.c` (60–109) | ⚠️ Nüanslı | `arena.xq` boyutu `dim` kadardır; $d_{\text{in}} = \text{hidden\_dim} > \text{dim}$ için harici `scratch` tamponu gerekir (§4.3.4). |
| Freestanding C99 (`<math.h>` / `libc` yok) ve bit-doğru simülasyon | `runtime_c/nodus_runtime.c`, `simulator/bit_accurate.py` | ✅ Doğrulandı | Yalnızca `<stdint.h>` ve `<stddef.h>` kullanır; FPU'suz MCU'larda `float32` soft-FP notu geçerlidir (§4.3.6). |

### 4.3. Akademik Şeffaflık Notları: Tespit Edilen 6 Somut Nüans

1. **SmoothQuant Serileştirme Sınırı:** `enable_smoothquant=True` ölçekleri yalnızca `LayerIR` içinde saklanır; `backend/bit_packer.py` bunları `.nodus` dosyasına yazmaz. Bu nedenle SmoothQuant yalnızca önceki Norm katmanına çevrimdışı füzyon senaryolarında kullanılmalıdır.
2. **Otomatik Hadamard Blok Tavanı:** Otomatik blok seçimi (`gptq_ternary.py`, satır 419–423) `max_block = min(128, in_features)` tavanı uygular (yalnızca $d_{\text{in}} = 2^k \le 256$ ise tam $d_{\text{in}}$ seçilir); bu sayede çevrimiçi FWHT maliyeti $7n$ ile sınırlanır.
3. **Monotoniklik Güvencesi Referans Seçimi:** `gptq_ternary.py` (satır 350–363) GPTQ'yu `AbsMean RTN + gamma*` ile kıyaslar; `Lloyd-Max RTN + gamma*` ile kıyaslamaz. Rejim E ($d=384, b=128$) deneyinde bunun somut etkisi (+1.51 dB potansiyel kazanç) gözlenmiştir.
4. **SRAM `NodusArena` vs. Katman `scratch` Tamponu:** $d_{\text{in}} = \text{hidden\_dim} > \text{dim}$ olan katmanlarda `nodus_layer_forward` çağrısı için `arena` dışında $4 d_{\max} + \operatorname{align}_4(d_{\max})$ bayt çalışma tamponu gerekir.
5. **Embedding / LM-Head İhracı:** `embed_tokens` ve `lm_head`, `ModelIR` ve SRAM `logits` bütçesinde budanır fakat `.nodus` ağırlık bloklarına henüz dahil edilmez.
6. **Yuvarlama ve FPU/Derleyici Taşınabilirliği:** Offline Python `float64` (round-half-to-even), C99 motoru `float32` (round-half-away-from-zero) kullanır. `nodus_matmul_158` iç döngüsü saf `int32_t` olmakla birlikte FWHT ve ölçekleme `float32` kullandığından FPU'suz MCU'larda derleyici soft-float kütüphanesine başvurur; ikili başlıklar GCC/Clang `__attribute__((packed))` ve little-endian düzeni varsayar.

---

## 5. Deneysel Değerlendirme ve Ablasyon Analizi

Tüm deneyler doğrudan deponun `nodus_math`, `backend`, `simulator` ve `runtime_c` modülleri çalıştırılarak gerçekleştirilmiştir. Rejim A–D için **10 bağımsız rastgele tohum** (`seed = 1..10`), Rejim E için 5 tohum kullanılmış; tüm yöntemler (W8A8 ve W4A8 dahil) MCU çıkarım gerçekliğini yansıtmak üzere aynı örnek-bazlı dinamik INT8 aktivasyon kuantalaması ($\mathcal{Q}_{A8}$) altında değerlendirilmiştir.

### 5.1. Deney 1: Hadamard (FWHT) Aykırı Değer Yayılımı ve Dağılım Gausslaşması

Normal (Gauss) dağılımın teorik basıklığı $\kappa = 3.00$'dır. Aşağıdaki tablo ve Şekil 1, FWHT'nin aşırı ağır kuyruklu aykırı değerleri ($\kappa \approx 200$–$455$) nasıl neredeyse tam Gauss dağılımına ($\kappa \approx 3.0$) dönüştürdüğünü ve INT8 aktivasyonlarının efektif çözünürlüğünü $+1.87$ ile $+2.94$ bit artırdığını göstermektedir:

| Rejim | Blok $b$ | $\kappa(X)$ Önce $\to$ Sonra | $\kappa(W)$ Önce $\to$ Sonra | $\operatorname{CF}(X)$ Önce $\to$ Sonra | $\operatorname{CF}(W)$ Önce $\to$ Sonra | Efektif INT8 Kazancı $\Delta B_{\text{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A:** Saf Gauss (1x) | 128 | $3.00 \to 2.99$ | $2.99 \to 3.02$ | $2.82 \to 2.82$ | $2.83 \to 2.84$ | $0.00\text{ bit}$ (korunur) |
| **B:** Orta Outlier (20x/15x Act, 5x W) | 128 | $138.21 \to \mathbf{2.98}$ | $12.08 \to \mathbf{3.01}$ | $8.37 \to \mathbf{2.29}$ | $4.11 \to \mathbf{2.80}$ | **$+1.87\text{ bit}$** |
| **C:** Şiddetli LLM (75x/55x Act, 18x W) | 128 | $197.40 \to \mathbf{2.97}$ | $192.20 \to \mathbf{2.96}$ | $9.90 \to \mathbf{1.68}$ | $7.45 \to \mathbf{2.43}$ | **$+2.56\text{ bit}$** |
| **D:** Aşırı Outlier (150x/100x Act, 30x W) | 128 | $211.97 \to \mathbf{2.97}$ | $287.02 \to \mathbf{2.94}$ | $10.12 \to \mathbf{1.51}$ | $8.64 \to \mathbf{2.18}$ | **$+2.75\text{ bit}$** |
| **E:** $2^k$ Olmayan ($d=384, b=128$) | 128 | $455.48 \to \mathbf{3.77}$ | $197.35 \to \mathbf{3.62}$ | $15.78 \to \mathbf{2.06}$ | $11.19 \to \mathbf{2.96}$ | **$+2.94\text{ bit}$** |

![Şekil 1: Hadamard Aykırı Değer Yayılımı, Ağırlık Gausslaşması ve Çıktı Sadakati](figures/03_fwht_outlier_dispersion.png)

### 5.2. Deney 2: 5 Rejimde Bileşen Ablasyonu, Sürekli Outlier Taraması ve Genelleme

![Şekil 2: Standart Kuantalama Yöntemleri vs. Nodus 1.58-Bit Kosinüs ve SNR Karşılaştırması](figures/01_cosine_snr_ablation.png)

![Şekil 3: 1x–200x Aykırı Değer Şiddeti Taramasında Standart Yöntemlerde Çöküş vs. Nodus Kararlılığı](figures/02_outlier_sweep_curve.png)

#### Tablo A — Kosinüs Benzerliği ($\cos(Y, \hat{Y})$, $\mu \pm \sigma$; Hedef $> 0.95$)

| Yöntem | Depolama Biti | Rejim A: Saf Gauss | Rejim B: Orta Outlier (20x) | Rejim C: Şiddetli LLM (75x) | Rejim D: Aşırı Outlier (150x) | Rejim E: $d=384, b=128$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **W8A8 RTN** *(Üst Referans)* | 8.0 bit | $0.9999 \pm 0.0000$ | $0.9998 \pm 0.0000$ | $0.9997 \pm 0.0001$ | $0.9996 \pm 0.0001$ | $0.9999 \pm 0.0000$ |
| **W4A8 RTN** *(4-Bit Referans)* | 4.0 bit | $0.9862 \pm 0.0020$ | $0.9674 \pm 0.0042$ | $0.9709 \pm 0.0054$ | $0.9825 \pm 0.0047$ | $0.9860 \pm 0.0017$ |
| Naive 1.58b RTN (AbsMean) | 2.0 bit | $0.8869 \pm 0.0022$ | $0.7439 \pm 0.0087$ | $0.6590 \pm 0.0097$ | $0.6500 \pm 0.0101$ | $0.7211 \pm 0.0105$ |
| OptScale 1.58b RTN (Lloyd-Max) | 2.0 bit | $0.8998 \pm 0.0017$ | $0.7700 \pm 0.0071$ | $0.6892 \pm 0.0061$ | $0.6945 \pm 0.0069$ | $0.7420 \pm 0.0106$ |
| GPTQ Only 1.58b (FWHT yok) | 2.0 bit | **$0.9204 \pm 0.0010$** | $0.7569 \pm 0.0127$ | $0.6199 \pm 0.0307$ | $0.6026 \pm 0.0314$ | $0.7401 \pm 0.0128$ |
| FWHT + Naive RTN 1.58b | 2.0 bit | $0.8861 \pm 0.0012$ | $0.9675 \pm 0.0027$ | $0.9569 \pm 0.0045$ | $0.9391 \pm 0.0063$ | $0.9636 \pm 0.0035$ |
| FWHT + OptScale RTN 1.58b | 2.0 bit | $0.8991 \pm 0.0014$ | $0.9712 \pm 0.0030$ | $0.9726 \pm 0.0033$ | $0.9628 \pm 0.0050$ | **$0.9772 \pm 0.0029$** |
| **Nodus Full 1.58b (FWHT+GPTQ)** | **2.0 bit** | **$0.9190 \pm 0.0009$** | **$0.9878 \pm 0.0012$** | **$0.9781 \pm 0.0037$** | **$0.9724 \pm 0.0042$** | **$0.9612 \pm 0.0040$** |
| Nodus + SmoothQuant ($\alpha=0.5$) | 2.0 bit | $0.9181 \pm 0.0008$ | $0.9760 \pm 0.0017$ | $0.9700 \pm 0.0043$ | $0.9687 \pm 0.0047$ | $0.9498 \pm 0.0041$ |

#### Tablo B — Çıktı Sinyal-Gürültü Oranı ($\text{SNR}$, dB; $\mu \pm \sigma$)

| Yöntem | Rejim A: Saf Gauss | Rejim B: Orta Outlier (20x) | Rejim C: Şiddetli LLM (75x) | Rejim D: Aşırı Outlier (150x) | Rejim E: $d=384, b=128$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W8A8 RTN** *(Üst Referans)* | $39.00 \pm 0.42$ | $39.50 \pm 0.42$ | $41.61 \pm 0.57$ | $42.04 \pm 0.60$ | $40.71 \pm 0.62$ |
| **W4A8 RTN** *(4-Bit Referans)* | $15.56 \pm 0.61$ | $16.13 \pm 0.59$ | $18.27 \pm 0.69$ | $18.67 \pm 0.74$ | $16.79 \pm 0.51$ |
| Naive 1.58b RTN (AbsMean) | $5.80 \pm 0.07$ | $1.29 \pm 0.06$ | $0.36 \pm 0.01$ | $0.23 \pm 0.01$ | $0.37 \pm 0.01$ |
| OptScale 1.58b RTN (Lloyd-Max) | $7.23 \pm 0.07$ | $3.78 \pm 0.11$ | $3.42 \pm 0.11$ | $3.73 \pm 0.12$ | $3.86 \pm 0.18$ |
| GPTQ Only 1.58b (FWHT yok) | **$8.21 \pm 0.05$** | $4.54 \pm 0.15$ | $3.36 \pm 0.17$ | $3.30 \pm 0.15$ | $4.09 \pm 0.18$ |
| FWHT + Naive RTN 1.58b | $5.78 \pm 0.03$ | $7.48 \pm 0.11$ | $7.13 \pm 0.29$ | $6.76 \pm 0.29$ | $5.56 \pm 0.19$ |
| FWHT + OptScale RTN 1.58b | $7.20 \pm 0.06$ | $16.69 \pm 0.46$ | **$14.58 \pm 0.78$** | $12.45 \pm 0.67$ | **$13.19 \pm 0.61$** |
| **Nodus Full 1.58b (FWHT+GPTQ)** | **$8.13 \pm 0.05$** | **$22.56 \pm 0.64$** | **$14.22 \pm 0.82$** | **$12.93 \pm 0.68$** | **$11.68 \pm 0.45$** |
| **Nodus Kazancı ($\Delta$ vs. Naive RTN)** | **$+2.33\text{ dB}$** | **$+21.28\text{ dB}$** | **$+13.86\text{ dB}$** | **$+12.70\text{ dB}$** | **$+11.31\text{ dB}$** |

![Şekil 4: Rejim C Bileşen Ablasyon Merdiveni ve Kalibrasyon–Test Genelleme Doğrulaması](figures/04_component_ablation_and_generalization.png)

**Temel Deneysel Bulgular:**
1. **GPTQ Tek Başına 1.58-Bit'te Aykırı Değerleri Kurtaramaz:** Rejim C'de `GPTQ Only` ($0.6199$ kosinüs) düz RTN'nin bile gerisine düşer; çünkü dar `[-1, +1]` kırpma aralığı aykırı sütundaki hatayı doygunluğa sürükler. Önce FWHT uygulanmadan 1.58-bit GPTQ kararlı çalışmaz.
2. **Döndürülmemiş W4A8'i Geçen 1.58-Bit Kalitesi:** Rejim B'de **Nodus 1.58-bit** ($0.9878$ kosinüs, $22.56\text{ dB}$ SNR), iki kat bellek ve çarpma donanımı kullanan W4A8 RTN'yi ($0.9674$, $16.13\text{ dB}$) **$+6.43\text{ dB}$** geçer. Rejim C'de W4A8 aykırı ağırlık nedeniyle ağırlıkların **$99.29\%$**'unu sıfırlarken, Nodus daha yüksek kosinüs ($0.9781 > 0.9709$) ve dengeli $44.1\%$ seyreklik sağlar.
3. **Kalibrasyon Kümesine Aşırı Uyum Yoktur:** Ayrı 10-tohumlu genelleme testinde ($N_{\text{calib}} = 256$ $\to$ görülmemiş $N_{\text{test}} = 256$), kalibrasyon ($0.9731$, $13.55\text{ dB}$) ile görülmemiş test kümesi ($0.9730$, $13.54\text{ dB}$) arasındaki fark yalnızca **$0.00017$** kosinüstür.

### 5.3. Deney 3: Freestanding C99 Motoru vs. Python Simülatörü Bit-Doğruluk Denetimi

| Test Durumu | Boyut $(m \times n)$ | FWHT Blok $b$ | FP32 $\to$ `.nodus` | Sıkıştırma | Maks. $\|y_{\text{C99}} - y_{\text{Py}}\|$ | IEEE-754 Bit Eşleşmesi | RTN Cos $\to$ C99 Cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pow2_64x128` | $128 \times 64$ | 64 | $32.0\text{ KB} \to 2.09\text{ KB}$ | $15.28\times$ | **`0.0`** | **EVET (100%)** | $0.8008 \to \mathbf{0.9825}$ |
| `NonPow2_96x192` | $192 \times 96$ | 32 | $72.0\text{ KB} \to 4.59\text{ KB}$ | $15.67\times$ | **`0.0`** | **EVET (100%)** | $0.7444 \to \mathbf{0.9544}$ |
| `NonMult4_67x53` | $53 \times 67$ | 0 (kapalı) | $13.87\text{ KB} \to 1.00\text{ KB}$ | $13.87\times$ | **`0.0`** | **EVET (100%)** | $0.8084 \to 0.8488$ |
| `SmallTransformer` | $256 \times 256$ | 256 | $256.0\text{ KB} \to 16.09\text{ KB}$ | $15.91\times$ | **`0.0`** | **EVET (100%)** | $0.7249 \to \mathbf{0.9934}$ |

### 5.4. Deney 4: Pareto Sınırı ve Gerçekçi Mimari Ölçekleme (Flash / SRAM / FWHT)

| Mimari Sınıfı | Katman / Parametre | FP32 Flash | FP16 Flash | W4 Flash | **Nodus `.nodus`** | Oran (FP32 / FP16) | `NodusArena` SRAM | Ek `scratch` SRAM | FWHT Oranı $\rho_{\text{FWHT}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiny-MLP** ($d=64, h=128, V=256$) | 4 / 32.8K | 128.0 KB | 64.0 KB | 16.0 KB | **8.16 KB** | $15.69\times$ / $7.85\times$ | 2.06 KB | 0.62 KB | $7.81\%$ |
| **Edge-SLM 6L** ($d=256, h=768, V=2048$) | 42 / 5.11M | 19.50 MB | 9.75 MB | 2.44 MB | **1.22 MB** | $15.99\times$ / $7.99\times$ | 13.25 KB | 3.75 KB | $2.07\%$ |
| **Smol-Transf. 12L** ($d=512, h=1536, V=4096$) | 84 / 40.9M | 156.0 MB | 78.0 MB | 19.50 MB | **9.75 MB** | $16.00\times$ / $8.00\times$ | 26.50 KB | 7.50 KB | $0.95\%$ |
| **Small-LLM 24L** ($d=896, h=4864, V=4096$) | 168 / 357.8M | 1.33 GB | 682.5 MB | 170.6 MB | **85.32 MB** | $16.00\times$ / $8.00\times$ | 42.88 KB | 23.75 KB | **$0.48\%$** |

![Şekil 5: Sıkıştırma–Doğruluk Pareto Sınırı ve Gerçekçi Mimari Flash Ölçeklemesi](figures/05_pareto_compression_and_c99_bitexact.png)

---

## 6. Tartışma, Sınırlılıklar ve Gelecek Araştırma Yol Haritası

1. **Gerçek Dil Modeli Perplexity Değerlendirmesi:** Bu çalışmadaki deneyler kontrollü sentetik aykırı-değer rejimleri üzerinde yürütülmüştür. Sonraki aşamada gerçek önceden eğitilmiş modeller (TinyStories-1M/15M, SmolLM-135M, Qwen2.5-0.5B) üzerinde WikiText-2 / C4 perplexity ve downstream görev ölçümlerinin raporlanması planlanmaktadır.
2. **Tam Autoregressive Transformer C99 Çekirdeği:** Mevcut C99 motoru tüm doğrusal projeksiyonlar için tam ve bit-doğrudur; uçtan uca token-üretimi için `RMSNorm`, `RoPE`, `SiLU/SwiGLU`, `Softmax`, statik `KV-Cache` ve budanmış `embed_tokens`/`lm_head` ikili ihracı eklenmelidir.
3. **Deneylerden Doğan Somut Algoritmik İyileştirmeler:** (i) Monotoniklik geri dönüşünün `AbsMean RTN` yerine **`Lloyd-Max RTN + gamma*`** ile güncellenmesi (Rejim E'de $+1.51\text{ dB}$ ek kazanç), (ii) $b < d_{\text{in}}$ bloklu FWHT için blok-bazlı `actorder` eklenmesi, (iii) FPU'suz MCU'lar için Q15/Q31 sabit-nokta FWHT çekirdeği geliştirilmesi ve (iv) `NodusArena` planlayıcısının `max(dim, hidden_dim)` çalışma tamponunu tek çatı altında kapsaması.
4. **Entropi-Yakın Paketleme Opsiyonu:** Flash darboğazı aşırı sıkı cihazlar için 2-bit paketlemeye (`16x`, %79.25 entropi verimliliği) ek olarak 5-trit/bayt taban-3 paketleme (`20x`, %99.06 verimlilik) seçeneği sunulabilir.

---

## Kaynakça (References)

[1] B. Hassibi and D. G. Stork, "Second order derivatives for network pruning: Optimal Brain Surgeon," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 5, 1993.

[2] E. Frantar and D. Alistarh, "Optimal Brain Compression: A framework for accurate post-training quantization and pruning," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, 2022.

[3] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate post-training quantization for generative pre-trained transformers," in *International Conference on Learning Representations (ICLR)*, 2023.

[4] J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, and S. Han, "AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration," in *Proceedings of Machine Learning and Systems (MLSys)*, 2024.

[5] T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer, "LLM.int8(): 8-bit matrix multiplication for transformers at scale," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 35, 2022.

[6] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, and S. Han, "SmoothQuant: Accurate and efficient post-training quantization for large language models," in *International Conference on Machine Learning (ICML)*, 2023.

[7] J. Chee, Y. Cai, V. Kuleshov, and C. De Sa, "QuIP: 2-bit quantization of large language models with guarantees," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[8] A. Tseng, J. Chee, Q. Sun, V. Kuleshov, and C. De Sa, "QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks," in *International Conference on Machine Learning (ICML)*, 2024.

[9] S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, and J. Hensman, "QuaRot: Outlier-free 4-bit inference in rotated LLMs," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[10] Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, and T. Blankevoort, "SpinQuant: LLM quantization with learned rotations," in *International Conference on Learning Representations (ICLR)*, 2025.

[11] F. Li, B. Zhang, and B. Liu, "Ternary weight networks," *arXiv preprint arXiv:1605.04711*, 2016.

[12] S. Ma, H. Wang, L. Ma, L. Wang, W. Wang, S. Huang, L. Dong, R. Wang, J. Xue, and F. Wei, "The era of 1-bit LLMs: All large language models are in 1.58 bits," *arXiv preprint arXiv:2402.17764*, 2024.

[13] J. Wang, S. Ma, H. Wang, et al., "bitnet.cpp: Official inference framework for 1-bit LLMs," Microsoft Research Technical Report / Software Release, 2024.

[14] Y. Shang, Z. Yuan, Q. Wu, and Z. Dong, "PB-LLM: Partially binarized large language models," in *International Conference on Learning Representations (ICLR)*, 2024.

[15] W. Huang, Y. Liu, H. Qin, Y. Li, S. Zhang, X. Liu, M. Magno, and X. Qi, "BiLLM: Pushing the limit of post-training quantization for LLMs," in *International Conference on Machine Learning (ICML)*, 2024.

[16] L. Lai, N. Suda, and V. Chandra, "CMSIS-NN: Efficient neural network kernels for Arm Cortex-M CPUs," *arXiv preprint arXiv:1801.06601*, 2018.

[17] J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, and S. Han, "MCUNet: Tiny deep learning on IoT devices," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020.

[18] R. David, J. Duke, A. Jain, V. Janapa Reddi, N. Jeffries, J. Li, N. Kreeger, I. Nappier, M. Natraj, S. Regev, R. Rhodes, T. Wang, and P. Warden, "TensorFlow Lite Micro: Embedded machine learning for TinyML systems," in *Proceedings of Machine Learning and Systems (MLSys)*, 2021.

[19] J. Max, "Quantizing for minimum distortion," *IRE Transactions on Information Theory*, vol. 6, no. 1, pp. 7–12, 1960.

[20] S. P. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
