# Nodus Compiler

**Nodus Compiler** is an open-source, MCU-agnostic AI model quantizer and transcompiler developed by **Nodus Labs**. It compresses standard FP16/FP32 neural networks and small language models into an ultra-low-bit **1.58-bit ternary format (`{-1, 0, +1}`)** without requiring retraining or fine-tuning, and compiles them into zero-dependency **C99 code** or compact **`.nodus` binary files** for resource-constrained microcontrollers (such as ESP32, STM32, RP2040, and RISC-V).

---

## Why Nodus Compiler?

Running modern AI models on microcontrollers is difficult because of strict Flash and SRAM limits, as well as the lack of floating-point units (FPU) on many low-cost chips. Standard post-training quantization often causes a sharp drop in accuracy when weights are reduced below 4 bits.

Nodus Compiler solves this by acting as a **model rehabilitation and compression compiler**:
* **No Fine-Tuning Required:** Directly converts pre-trained `.safetensors` or `.onnx` models.
* **Accuracy Recovery Pipeline:** Uses mathematical transformations (Hadamard rotations and error compensation) to preserve model intelligence at 1.58 bits.
* **Multiplication-Free Inference:** Replaces heavy floating-point multiplications with simple integer addition and subtraction (`+1`, `-1`, `0`).
* **Zero Dynamic Memory (`malloc`-free):** Uses a static `tensor_arena` memory planner so models run safely on bare-metal microcontrollers without heap fragmentation.

---

## Core Architecture

The compiler follows a classic three-stage compiler design:

1. **Frontend (`nodus_compiler/frontend/`)**
   * Parses standard model weights and configurations (`loader.py`).
   * Prunes unnecessary vocabulary tokens to fit strict Flash budgets.
   * Builds a hardware-independent Intermediate Representation (`ir.py`).

2. **Middle-End Optimizer (`nodus_compiler/core/`)**
   * **Hadamard Rotation (`hadamard.py`):** Spreads activation and weight outliers evenly across channels before quantization.
   * **Ternary Quantization (`gptq_ternary.py`):** Maps weights to `{-1, 0, +1}` using `AbsMean` scaling and Hessian-based error compensation to keep cosine similarity above 95%.

3. **Backend & Simulator (`nodus_compiler/backend/` & `simulator/`)**
   * **2-Bit Weight Packing (`bit_packer.py`):** Packs 4 ternary weights into a single `uint8_t` byte (`16x` compression compared to FP32).
   * **Static Memory Planner (`memory_planner.py`):** Calculates exact buffer offsets to reuse memory across layers inside a fixed SRAM limit.
   * **C99 Codegen (`c99_codegen.py`):** Exports a portable `.h` header with read-only Flash arrays (`const uint8_t[]`).
   * **Bit-Accurate Simulator (`bit_accurate.py`):** Verifies the packed binary in Python using the exact integer logic of the target hardware.

4. **Portable C99 Runtime (`runtime_c/`)**
   * Lightweight, dependency-free inference engine (`nodus_runtime.h` and `nodus_runtime.c`) that compiles with GCC, Clang, Keil, or ESP-IDF.

---

## Project Structure

```text
nodus-compiler/
├── nodus_compiler/
│   ├── frontend/
│   │   ├── ir.py               # Intermediate Representation (TensorIR, LayerIR, ModelIR)
│   │   └── loader.py           # Model parser and vocabulary pruner
│   ├── core/
│   │   ├── hadamard.py         # Orthogonal Hadamard transform for outlier smoothing
│   │   └── gptq_ternary.py     # 1.58-bit quantization and error compensation
│   ├── backend/
│   │   ├── bit_packer.py       # 4-weights-per-byte encoder and .nodus binary exporter
│   │   ├── memory_planner.py   # Static SRAM tensor_arena calculator
│   │   └── c99_codegen.py      # Portable C99 Flash array generator
│   └── simulator/
│       └── bit_accurate.py     # Hardware-equivalent integer inference simulator
├── runtime_c/
│   ├── nodus_runtime.h         # Portable C99 header and 64-byte binary spec
│   └── nodus_runtime.c         # Multiplication-free matmul_158 inference engine
└── requirements.txt