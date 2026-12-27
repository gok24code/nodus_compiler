# Nodus v5 Streaming Transformer & MCU Paged Architecture

Nodus v5 extends the v4 binary format with a 32-byte-aligned Transformer streaming section at `header.reserved[16..19]` (`transformer_meta_offset`) to enable **3-tier MCU execution (CPU ↔ SRAM ↔ Flash/SD Storage)** on devices such as ESP32 (≤320 KB SRAM) without `malloc`.

## Key Additions in v5
1. **`NodusTransformerHeader` (64 bytes):** Stores `n_blocks`, `n_kv_heads`, `head_dim`, `vocab_size`, `dim`, `hidden_dim`, `rms_norm_eps`, `rope_theta`, `flags`, and absolute file offsets for `NodusBlockDesc[]`, `final_norm`, row-wise INT8 `embed_tokens`, and row-wise INT8 `lm_head` (zero duplication when `tie_word_embeddings` is set).
2. **`NodusBlockDesc` (40 bytes per block):** Maps each decoder block's 7 projections (`q/k/v/o/gate/up/down`), `attn_norm_offset`, `ffn_norm_offset`, and column-major flag.
3. **Column-Major Sparse `down_proj` (`NODUS_V5_FLAG_COL_MAJOR`):** Stores `down_proj` packed column-wise so active-neuron FFN gating (`silu(gate)` top-K) fetches **only active rows** of `up_proj` and **only active columns** of `down_proj` contiguously from Flash/SD—skipping both I/O and CPU compute for inactive neurons.
4. **Chunked LM-Head & INT8 KV-Cache:** Never allocates `float logits[vocab_size]` in SRAM; streams `lm_head` through a single reusable `weight_slab` (e.g. 4 KB) and stores K/V cache in per-head symmetric INT8 (4x SRAM reduction).
