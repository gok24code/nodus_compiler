# Nodus Compiler

**Nodus Compiler** is an open-source, MCU-agnostic AI model rehabilitation quantizer and transcompiler developed by **Nodus Labs**. It compresses standard pre-trained FP16/FP32 neural networks and small language models into an ultra-low-bit **1.58-bit ternary format (`{-1, 0, +1}`)** without retraining or fine-tuning, and compiles them into zero-dependency, `malloc`-free **C99 code** and 32-byte-aligned **`.nodus` binary files** for resource-constrained microcontrollers (such as ESP32, STM32, RP2040, and RISC-V).

---

## Why Nodus Compiler?

Running pre-trained models on microcontrollers is difficult because of strict Flash and SRAM limits and the absence of floating-point units (FPU) on many low-cost chips. Naive post-training quantization (round-to-nearest `AbsMean`) on models that were **not** trained with QAT/BitNet causes severe accuracy collapse ("brain damage") below 4 bits due to activation and weight channel outliers.

Nodus Compiler solves this by acting as a **model rehabilitation and compression compiler**:

* **No Fine-Tuning Required:** Directly loads pre-trained `.safetensors` (HuggingFace or custom layouts) and `.onnx` (`Gemm`/`MatMul`) models.
* **Accuracy Recovery Pipeline:** Combines optional SmoothQuant channel migration, block-diagonal **Fast Walsh-Hadamard Transforms (FWHT)** for outlier smoothing, **Hessian-based GPTQ error compensation** ($H = \frac{2}{N} X^T X + \lambda I$), and closed-form optimal output scale refinement to keep cosine similarity above **0.95** at 1.58 bits even under extreme channel outliers.
* **Multiplication-Free Inference:** Replaces floating-point matrix multiplications with integer addition and subtraction (`+1`, `-1`, `0`) using 2-bit packed weights (`4 weights / byte`).
* **Zero Dynamic Memory (`malloc`-free):** Plans a static 4-byte-aligned `tensor_arena` verified against your target `--sram` budget, and compiles cleanly with `-std=c99 -ffreestanding` (zero `<math.h>` or `libc` runtime dependency).

---

## Core Architecture

The compiler follows a classic three-stage compiler design orchestrated by `compiler.py`:

1. **Frontend (`frontend/`)**
   * **Intermediate Representation (`ir.py`):** Hardware-independent `TensorIR`, `LayerIR`, and `ModelIR` dataclasses with quantization metadata and accuracy metrics.
   * **Model Loader & Vocabulary Pruner (`loader.py`):** Reads `.safetensors` (with or without the `safetensors` package via spec-compliant NumPy fallback, supporting FP32/FP16/BF16) and `.onnx` models, orders transformer projections cleanly, and prunes `embed_tokens` / `lm_head` to fit Flash budgets (`max_vocab` or explicit `keep_token_ids`).

2. **Middle-End Rehabilitation & Quantizer (`nodus_math/core/`)**
   * **Hadamard Rotation (`hadamard.py`):** Orthonormal Sylvester Hadamard matrices (`generate_hadamard`) and $O(n \log b)$ block-diagonal **FWHT** (`fwht_1d`, `apply_hadamard_rotation`) supporting both power-of-2 and non-power-of-2 model dimensions.
   * **GPTQ Ternary Quantization (`gptq_ternary.py`):** SmoothQuant channel balancing (`compute_smooth_scales`), Hessian Cholesky-based GPTQ column-by-column error compensation (`quantize_ternary_gptq`), closed-form least-squares `gamma` refinement, and the unified `rehabilitate_and_quantize_layer` pipeline with baseline vs. rehabilitated metrics.

3. **Backend & Simulator (`backend/` & `simulator/`)**
   * **2-Bit Weight Packer (`bit_packer.py`):** Vectorized row-wise 4-weights-per-byte encoder (`pack_ternary_row`, `pack_ternary_matrix`) and `.nodus` exporter (`export_nodus_binary`) writing a 64-byte `NodusHeader`, `float32` scale table, 16-byte `NodusLayerDesc` table, and 32-byte-aligned weight blocks.
   * **Static Memory Planner (`memory_planner.py`):** Computes 4-byte-aligned SRAM offsets for `NodusArena` (`x`, `xb`, `hb`, `xq`, `logits`) and raises `MemoryError` if the target SRAM budget is exceeded.
   * **C99 Codegen (`c99_codegen.py`):** Emits a standalone, include-guarded `.h` file containing `NODUS_ARENA_SIZE`, `NODUS_FLASH_SIZE`, buffer offsets, and `static const uint8_t nodus_weights_flash[]`.
   * **Bit-Accurate Simulator (`bit_accurate.py`):** Loads `.nodus` binaries from disk (`load_nodus_binary`, `NodusSimulator`) and runs the exact `float32` FWHT + INT8 rounding + `int32` multiplication-free add/sub logic of the C99 runtime.

4. **Portable C99 Runtime (`runtime_c/`)**
   * Freestanding, dependency-free C99 engine (`nodus_runtime.h` & `nodus_runtime.c`) providing `nodus_init`, `nodus_arena_init`, in-place `nodus_fwht_f32`, `nodus_quantize_activation_int8`, multiplication-free `nodus_matmul_158`, and `nodus_layer_forward`. Compiles cleanly with GCC, Clang, Keil, or ESP-IDF using `-std=c99 -ffreestanding`.

---

## Project Structure

```text
nodus_compiler/
├── compiler.py                    # End-to-end compilation pipeline & CLI
├── frontend/
│   ├── ir.py                      # TensorIR, LayerIR, ModelIR
│   └── loader.py                  # .safetensors & .onnx loader + vocabulary pruner
├── nodus_math/
│   └── core/
│       ├── hadamard.py            # Sylvester Hadamard & O(n log b) block FWHT
│       └── gptq_ternary.py        # SmoothQuant + Hessian GPTQ 1.58-bit rehabilitation
├── backend/
│   ├── bit_packer.py              # Row-wise 2-bit packer & 32-byte aligned .nodus exporter
│   ├── memory_planner.py          # Static SRAM tensor_arena planner & budget checker
│   └── c99_codegen.py             # Standalone C99 Flash header generator
├── simulator/
│   └── bit_accurate.py            # .nodus loader & C99 bit-exact reference simulator
├── runtime_c/
│   ├── nodus_runtime.h            # 64-byte NodusHeader, 16-byte NodusLayerDesc, API
│   └── nodus_runtime.c            # Freestanding C99 FWHT + multiplication-free matmul_158
├── tests/
│   └── test_nodus_compiler.py     # Full Python + compiled C99 verification suite
├── figures/                       # 300 DPI ablation, outlier-sweep & Pareto charts (.png)
├── technics.md                    # Technical capabilities, binary spec & code reference
├── NODUS_MATHEMATICAL_MODEL.md    # Academic R&D paper, math proofs & comparative benchmarks
├── NODUS_MATHEMATICAL_MODEL.pdf   # Print-ready A4 PDF version of the R&D paper
└── requirements.txt
```

---

## Documentation & Research Paper

For readers, engineers, and academic reviewers who want to inspect the mathematical foundations, code-level architecture, or empirical benchmarks in depth:

* **[Academic R&D Paper & Mathematical Model (`NODUS_MATHEMATICAL_MODEL.md`)](./NODUS_MATHEMATICAL_MODEL.md)** — Complete formal mathematical proofs (Lloyd-Max Gaussian SQNR bound, block-diagonal FWHT outlier dispersion, Cholesky-Schur GPTQ update, `int32_t` overflow bound), 20-reference related-work review, code verification audit, and 10-seed controlled ablation studies with embedded charts.
* **[Print-Ready Academic Paper (`NODUS_MATHEMATICAL_MODEL.pdf`)](./NODUS_MATHEMATICAL_MODEL.pdf)** — Typeset 9-page A4 PDF edition with vector equations, booktabs tables, and 300 DPI figures.
* **[Technical Capabilities & Full Code Reference (`technics.md`)](./technics.md)** — Detailed engineering overview, `.nodus` v1 binary specification, static SRAM layout, and function-by-function repository reference.
* **[Benchmark & Ablation Figures (`figures/`)](./figures/)** — High-resolution comparison charts (`01`–`05`) contrasting standard quantization baselines (`W8A8`, `W4A8`, Naive 1.58-bit RTN, GPTQ-only) against Nodus 1.58-bit.

---

## Quick Start

### Compile a Model via CLI

```bash
python3 compiler.py \
  --model path/to/model_dir_or_file.onnx \
  --out-dir build/out \
  --sram 262144 \
  --max-vocab 4096
```

Optional flags:
* `--calibration calib.npy`: Calibration activation tensor for Hessian-aware GPTQ rehabilitation.
* `--hadamard-block 128`: Explicit power-of-2 FWHT block size (`0` to disable, omitted for automatic selection).
* `--prefix nodus`: Symbol prefix for generated C header macros and Flash array.
* `--json`: Output the full compilation & accuracy recovery report as JSON.

### Compile & Verify C99 Runtime

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding -c runtime_c/nodus_runtime.c -o nodus_runtime.o
```

### Run the Full Test Suite (Python + Native C99)

```bash
python3 -m unittest discover -s tests -v
```
