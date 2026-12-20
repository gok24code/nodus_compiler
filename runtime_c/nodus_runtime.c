#include "nodus_runtime.h"

static size_t nodus_align4(size_t n) {
    return (n + 3u) & ~(size_t)3u;
}

static int nodus_is_pow2(int n) {
    return (n >= 1) && ((n & (n - 1)) == 0);
}

static float nodus_inv_sqrt_pow2(int block_size) {
    float scale = 1.0f;
    int b = block_size;
    while (b >= 4) {
        scale *= 0.5f;
        b >>= 2;
    }
    if (b == 2) {
        scale *= 0.70710678118654752440f; /* 1 / sqrt(2) */
    }
    return scale;
}

int nodus_init(NodusModel* model, const uint8_t* flash_base_ptr) {
    const NodusHeader* hdr;
    size_t scale_table_bytes;

    if (model == NULL || flash_base_ptr == NULL) {
        return NODUS_ERR_NULL;
    }

    hdr = (const NodusHeader*)flash_base_ptr;
    if (hdr->magic_number != NODUS_MAGIC_NUMBER) {
        return NODUS_ERR_MAGIC;
    }
    if (hdr->version != NODUS_FORMAT_VERSION && hdr->version != NODUS_FORMAT_VERSION_V2) {
        return NODUS_ERR_VERSION;
    }

    scale_table_bytes = (size_t)hdr->n_layers * sizeof(float);

    model->header = hdr;
    model->scale_table = (const float*)(flash_base_ptr + sizeof(NodusHeader));

    if (hdr->layer_desc_offset != 0u) {
        model->layer_descs = (const NodusLayerDesc*)(flash_base_ptr + hdr->layer_desc_offset);
    } else if (hdr->version == NODUS_FORMAT_VERSION_V2) {
        return NODUS_ERR_INVALID;
    } else {
        model->layer_descs = NULL;
    }

    if (hdr->weights_offset != 0u) {
        model->packed_weights = flash_base_ptr + hdr->weights_offset;
    } else if (hdr->version == NODUS_FORMAT_VERSION_V2) {
        return NODUS_ERR_INVALID;
    } else {
        model->packed_weights = flash_base_ptr + sizeof(NodusHeader) + scale_table_bytes;
    }

    return NODUS_OK;
}

int nodus_arena_init(NodusArena* arena, uint8_t* buffer, size_t buffer_size,
                     const NodusHeader* header) {
    size_t x_bytes;
    size_t xb_bytes;
    size_t hb_bytes;
    size_t xq_bytes;
    size_t logits_bytes;
    size_t offset = 0u;

    if (arena == NULL || buffer == NULL || header == NULL) {
        return NODUS_ERR_NULL;
    }

    x_bytes      = (size_t)header->dim * sizeof(float);
    xb_bytes     = (size_t)header->dim * sizeof(float);
    hb_bytes     = (size_t)header->hidden_dim * sizeof(float);
    xq_bytes     = nodus_align4((size_t)header->dim * sizeof(int8_t));
    logits_bytes = (size_t)header->vocab_size * sizeof(float);

    if (x_bytes > buffer_size - offset) {
        return NODUS_ERR_NOMEM;
    }
    arena->x = (float*)(buffer + offset);
    offset += x_bytes;

    if (xb_bytes > buffer_size - offset) {
        return NODUS_ERR_NOMEM;
    }
    arena->xb = (float*)(buffer + offset);
    offset += xb_bytes;

    if (hb_bytes > buffer_size - offset) {
        return NODUS_ERR_NOMEM;
    }
    arena->hb = (float*)(buffer + offset);
    offset += hb_bytes;

    if (xq_bytes > buffer_size - offset) {
        return NODUS_ERR_NOMEM;
    }
    arena->xq = (int8_t*)(buffer + offset);
    offset += xq_bytes;

    if (logits_bytes > buffer_size - offset) {
        return NODUS_ERR_NOMEM;
    }
    arena->logits = (float*)(buffer + offset);

    return NODUS_OK;
}

int nodus_fwht_f32(float* x, int n, int block_size) {
    int block_start;
    float norm;

    if (x == NULL) {
        return NODUS_ERR_NULL;
    }
    if (n <= 0 || !nodus_is_pow2(block_size) || (n % block_size) != 0) {
        return NODUS_ERR_INVALID;
    }
    if (block_size == 1) {
        return NODUS_OK;
    }

    norm = nodus_inv_sqrt_pow2(block_size);

    for (block_start = 0; block_start < n; block_start += block_size) {
        float* blk = x + block_start;
        int h;
        int i;

        for (h = 1; h < block_size; h <<= 1) {
            int step = h << 1;
            for (i = 0; i < block_size; i += step) {
                int j;
                for (j = i; j < i + h; ++j) {
                    float a = blk[j];
                    float b = blk[j + h];
                    blk[j]     = a + b;
                    blk[j + h] = a - b;
                }
            }
        }

        for (i = 0; i < block_size; ++i) {
            blk[i] *= norm;
        }
    }

    return NODUS_OK;
}

float nodus_quantize_activation_int8(int8_t* x_q, const float* x, int n) {
    float max_val = 0.0f;
    float scale_x;
    float inv_scale;
    int i;

    if (x_q == NULL || x == NULL || n <= 0) {
        return 0.0f;
    }

    for (i = 0; i < n; ++i) {
        float v = x[i] < 0.0f ? -x[i] : x[i];
        if (v > max_val) {
            max_val = v;
        }
    }

    scale_x = (max_val + 1e-8f) / 127.0f;
    inv_scale = 1.0f / scale_x;

    for (i = 0; i < n; ++i) {
        float scaled = x[i] * inv_scale;
        int q = (scaled >= 0.0f) ? (int)(scaled + 0.5f) : (int)(scaled - 0.5f);
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        x_q[i] = (int8_t)q;
    }

    return scale_x;
}

static int32_t nodus_dot_row_158(const int8_t* x_q, const uint8_t* w_row, int in_features) {
    int32_t acc = 0;
    int j = 0;
    int b = 0;

    /* 4'erli paketlenmiş baytlar için çarpma olmadan toplama/çıkarma */
    for (; j + 4 <= in_features; j += 4, ++b) {
        uint8_t packed = w_row[b];
        uint8_t w0 = packed & 0x03u;
        uint8_t w1 = (packed >> 2) & 0x03u;
        uint8_t w2 = (packed >> 4) & 0x03u;
        uint8_t w3 = (packed >> 6) & 0x03u;

        if (w0 == 1u) {
            acc += (int32_t)x_q[j];
        } else if (w0 == 2u) {
            acc -= (int32_t)x_q[j];
        }

        if (w1 == 1u) {
            acc += (int32_t)x_q[j + 1];
        } else if (w1 == 2u) {
            acc -= (int32_t)x_q[j + 1];
        }

        if (w2 == 1u) {
            acc += (int32_t)x_q[j + 2];
        } else if (w2 == 2u) {
            acc -= (int32_t)x_q[j + 2];
        }

        if (w3 == 1u) {
            acc += (int32_t)x_q[j + 3];
        } else if (w3 == 2u) {
            acc -= (int32_t)x_q[j + 3];
        }
    }

    /* in_features 4'ün katı değilse kalan son 1-3 ağırlığı güvenli biçimde işle */
    if (j < in_features) {
        uint8_t packed = w_row[b];
        int shift = 0;
        for (; j < in_features; ++j, shift += 2) {
            uint8_t w = (uint8_t)((packed >> shift) & 0x03u);
            if (w == 1u) {
                acc += (int32_t)x_q[j];
            } else if (w == 2u) {
                acc -= (int32_t)x_q[j];
            }
        }
    }

    return acc;
}

void nodus_matmul_158(float* out, const int8_t* x_q, const uint8_t* w_packed,
                      int in_features, int out_features, float gamma, float scale_x) {
    const int row_bytes = (in_features + 3) >> 2;
    const float combined_scale = gamma * scale_x;
    int i;

    if (out == NULL || x_q == NULL || w_packed == NULL ||
        in_features <= 0 || out_features <= 0) {
        return;
    }

    for (i = 0; i < out_features; ++i) {
        const uint8_t* w_row = w_packed + ((size_t)i * (size_t)row_bytes);
        int32_t acc = nodus_dot_row_158(x_q, w_row, in_features);
        out[i] = (float)acc * combined_scale;
    }
}

void nodus_matmul_158_per_row(float* out, const int8_t* x_q, const uint8_t* w_packed,
                              int in_features, int out_features,
                              const float* row_gammas, float scale_x) {
    const int row_bytes = (in_features + 3) >> 2;
    int i;

    if (out == NULL || x_q == NULL || w_packed == NULL || row_gammas == NULL ||
        in_features <= 0 || out_features <= 0) {
        return;
    }

    for (i = 0; i < out_features; ++i) {
        const uint8_t* w_row = w_packed + ((size_t)i * (size_t)row_bytes);
        int32_t acc = nodus_dot_row_158(x_q, w_row, in_features);
        float combined_scale = row_gammas[i] * scale_x;
        out[i] = (float)acc * combined_scale;
    }
}

int nodus_layer_forward(const NodusModel* model, uint32_t layer_idx,
                        float* out, const float* in,
                        float* scratch_f32, int8_t* scratch_i8) {
    const NodusLayerDesc* desc;
    const uint8_t* w_ptr;
    int in_features;
    int out_features;
    float scale_x;
    int i;

    if (model == NULL || model->header == NULL || model->layer_descs == NULL ||
        out == NULL || in == NULL || scratch_f32 == NULL || scratch_i8 == NULL) {
        return NODUS_ERR_NULL;
    }

    if (layer_idx >= model->header->n_layers) {
        return NODUS_ERR_INVALID;
    }

    desc = &model->layer_descs[layer_idx];
    in_features = (int)desc->in_features;
    out_features = (int)desc->out_features;
    w_ptr = model->packed_weights + desc->weight_offset;

    for (i = 0; i < in_features; ++i) {
        scratch_f32[i] = in[i];
    }

    if (desc->hadamard_block_size > 1u) {
        int rc = nodus_fwht_f32(scratch_f32, in_features, (int)desc->hadamard_block_size);
        if (rc != NODUS_OK) {
            return rc;
        }
    }

    scale_x = nodus_quantize_activation_int8(scratch_i8, scratch_f32, in_features);

    if (model->header->version == NODUS_FORMAT_VERSION_V2) {
        size_t scale_offset = 0u;
        uint32_t k;
        for (k = 0u; k < layer_idx; ++k) {
            scale_offset += (size_t)model->layer_descs[k].out_features;
        }
        nodus_matmul_158_per_row(
            out, scratch_i8, w_ptr, in_features, out_features,
            model->scale_table + scale_offset, scale_x
        );
    } else {
        nodus_matmul_158(
            out, scratch_i8, w_ptr, in_features, out_features,
            model->scale_table[layer_idx], scale_x
        );
    }

    return NODUS_OK;
}
