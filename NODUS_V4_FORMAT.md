# Nodus v4 binary format

v4 extends the v3 layout with an optional sparse residual ternary plane per layer. Models without residuals continue to use the existing v1–v3 formats.

All integer fields are little-endian. The 64-byte header remains unchanged in size. The reserved words contain the group size, bias table offset, residual table offset and optional SmoothQuant offset table in the first four uint32 slots. Offsets are absolute byte offsets from the start of the file.

The residual table has one 16-byte record per layer, in layer order. Each record contains four uint32 values: selected input column count, index offset, scale offset and packed weight offset. A zero count means no residual for that layer.

Indices are sorted, unique uint32 input column indices. Scales are one float32 per output row. Weights are a row-major ternary matrix with shape (output features, selected columns), packed using the same 2-bit row encoding as the main weights. Index and scale offsets are 4-byte aligned. The main weight area remains 32-byte aligned.

At inference, the input is transformed as for the base plane. The selected columns are gathered and quantized independently to int8. The residual matrix product is added to the base result before bias. The C runtime uses the caller's existing scratch buffers.

v4 requires a v4-aware runtime. v1–v3 readers cannot interpret residual records.

The optional SmoothQuant table contains one absolute uint32 offset per layer. Zero means no smoothing. Each nonzero offset points to input-feature-count float32 scales. Inputs are divided by these scales before the Hadamard transform.
