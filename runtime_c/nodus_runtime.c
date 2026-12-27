#include "nodus_runtime.h"

static uint32_t nodus_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static float nodus_sqrtf(float x) {
    float norm;
    float scale = 1.0f;
    float y;
    int i;
    if (x <= 0.0f) {
        return 0.0f;
    }
    norm = x;
    while (norm >= 2.0f) {
        norm *= 0.25f;
        scale *= 2.0f;
    }
    while (norm < 0.5f) {
        norm *= 4.0f;
        scale *= 0.5f;
    }
    y = 0.5f * (1.0f + norm);
    for (i = 0; i < 6; ++i) {
        y = 0.5f * (y + norm / y);
    }
    return y * scale;
}

static float nodus_expf(float x) {
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2 = 0.6931471805599453f;
    float kf;
    int k;
    float r;
    float p;
    if (x > 87.0f) {
        x = 87.0f;
    } else if (x < -87.0f) {
        return 0.0f;
    }
    kf = x * inv_ln2;
    k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    r = x - (float)k * ln2;
    p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    while (k > 0) {
        p *= 2.0f;
        --k;
    }
    while (k < 0) {
        p *= 0.5f;
        ++k;
    }
    return p;
}

static void nodus_sincosf(float x, float* out_s, float* out_c) {
    const float inv_pi_2 = 0.6366197723675814f;
    const float pi_2 = 1.5707963267948966f;
    float kf = x * inv_pi_2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float r = x - (float)k * pi_2;
    float r2 = r * r;
    float sr = r * (1.0f - r2 * 0.16666667f * (1.0f - r2 * 0.05f * (1.0f - r2 * 0.023809524f)));
    float cr = 1.0f - r2 * 0.5f * (1.0f - r2 * 0.083333336f * (1.0f - r2 * 0.033333335f * (1.0f - r2 * 0.017857144f)));
    int q = k & 3;
    if (q == 0) {
        *out_s = sr;
        *out_c = cr;
    } else if (q == 1) {
        *out_s = cr;
        *out_c = -sr;
    } else if (q == 2) {
        *out_s = -sr;
        *out_c = -cr;
    } else {
        *out_s = -cr;
        *out_c = sr;
    }
}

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
    if (hdr->version != NODUS_FORMAT_VERSION &&
        hdr->version != NODUS_FORMAT_VERSION_V2 &&
        hdr->version != NODUS_FORMAT_VERSION_V3 &&
        hdr->version != NODUS_FORMAT_VERSION_V4) {
        return NODUS_ERR_VERSION;
    }

    scale_table_bytes = (size_t)hdr->n_layers * sizeof(float);

    model->header = hdr;
    model->scale_table = (const float*)(flash_base_ptr + sizeof(NodusHeader));
    model->bias_table = NULL;
    model->group_size = 0u;
    model->residual_table = NULL;
    model->smooth_offsets = NULL;

    if (hdr->layer_desc_offset != 0u) {
        model->layer_descs = (const NodusLayerDesc*)(flash_base_ptr + hdr->layer_desc_offset);
    } else if (hdr->version >= NODUS_FORMAT_VERSION_V2) {
        return NODUS_ERR_INVALID;
    } else {
        model->layer_descs = NULL;
    }

    if (hdr->weights_offset != 0u) {
        model->packed_weights = flash_base_ptr + hdr->weights_offset;
    } else if (hdr->version >= NODUS_FORMAT_VERSION_V2) {
        return NODUS_ERR_INVALID;
    } else {
        model->packed_weights = flash_base_ptr + sizeof(NodusHeader) + scale_table_bytes;
    }

    if (hdr->version >= NODUS_FORMAT_VERSION_V3) {
        uint32_t bias_off;
        model->group_size = nodus_read_u32_le(hdr->reserved);
        bias_off = nodus_read_u32_le(hdr->reserved + 4u);
        if (bias_off != 0u) {
            model->bias_table = (const float*)(flash_base_ptr + bias_off);
        }
    }

    if (hdr->version == NODUS_FORMAT_VERSION_V4) {
        uint32_t off = nodus_read_u32_le(hdr->reserved + 8u);
        uint32_t i;
        if ((off & 3u) != 0u || off < hdr->layer_desc_offset ||
            (uint64_t)off + (uint64_t)hdr->n_layers * 16u > hdr->weights_offset)
            return NODUS_ERR_INVALID;
        model->residual_table = flash_base_ptr + off;
        {
            uint32_t smooth = nodus_read_u32_le(hdr->reserved + 12u);
            if (smooth != 0u) {
                if ((smooth & 3u) != 0u || (uint64_t)smooth < (uint64_t)off + (uint64_t)hdr->n_layers * 16u ||
                    (uint64_t)smooth + (uint64_t)hdr->n_layers * 4u > hdr->weights_offset)
                    return NODUS_ERR_INVALID;
                model->smooth_offsets = flash_base_ptr + smooth;
            }
        }
        for (i = 0u; i < hdr->n_layers; ++i) {
            const uint8_t* rec = model->residual_table + (size_t)i * 16u;
            uint32_t count = nodus_read_u32_le(rec);
            uint32_t idx_off = nodus_read_u32_le(rec + 4u);
            uint32_t scale_off = nodus_read_u32_le(rec + 8u);
            uint32_t weight_off = nodus_read_u32_le(rec + 12u);
            uint32_t in_f = model->layer_descs[i].in_features;
            uint32_t out_f = model->layer_descs[i].out_features;
            if (count == 0u) continue;
            if (count > in_f || (idx_off & 3u) != 0u || (scale_off & 3u) != 0u ||
                (uint64_t)idx_off < (uint64_t)off + (uint64_t)hdr->n_layers * 16u ||
                (uint64_t)idx_off + (uint64_t)count * 4u > scale_off ||
                (uint64_t)scale_off + (uint64_t)out_f * 4u > weight_off ||
                (uint64_t)weight_off + (uint64_t)out_f * (((uint64_t)count + 3u) / 4u) > hdr->weights_offset)
                return NODUS_ERR_INVALID;
        }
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

static int32_t nodus_dot_range_158(const int8_t* x_q, const uint8_t* w_row, int col_start, int col_end) {
    int32_t acc = 0;
    int j = col_start;

    while (j < col_end && (j & 3) != 0) {
        uint8_t packed = w_row[j >> 2];
        uint8_t w = (uint8_t)((packed >> ((j & 3) << 1)) & 0x03u);
        if (w == 1u) {
            acc += (int32_t)x_q[j];
        } else if (w == 2u) {
            acc -= (int32_t)x_q[j];
        }
        ++j;
    }

    for (; j + 4 <= col_end; j += 4) {
        uint8_t packed = w_row[j >> 2];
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

    for (; j < col_end; ++j) {
        uint8_t packed = w_row[j >> 2];
        uint8_t w = (uint8_t)((packed >> ((j & 3) << 1)) & 0x03u);
        if (w == 1u) {
            acc += (int32_t)x_q[j];
        } else if (w == 2u) {
            acc -= (int32_t)x_q[j];
        }
    }

    return acc;
}

static int32_t nodus_dot_row_158(const int8_t* x_q, const uint8_t* w_row, int in_features) {
    return nodus_dot_range_158(x_q, w_row, 0, in_features);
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

void nodus_matmul_158_grouped(float* out, const int8_t* x_q, const uint8_t* w_packed,
                              int in_features, int out_features, int group_size,
                              const float* group_gammas, float scale_x) {
    const int row_bytes = (in_features + 3) >> 2;
    int n_groups;
    int i;

    if (out == NULL || x_q == NULL || w_packed == NULL || group_gammas == NULL ||
        in_features <= 0 || out_features <= 0) {
        return;
    }
    if (group_size <= 0 || group_size >= in_features) {
        nodus_matmul_158_per_row(out, x_q, w_packed, in_features, out_features, group_gammas, scale_x);
        return;
    }

    n_groups = (in_features + group_size - 1) / group_size;
    for (i = 0; i < out_features; ++i) {
        const uint8_t* w_row = w_packed + ((size_t)i * (size_t)row_bytes);
        const float* row_g = group_gammas + ((size_t)i * (size_t)n_groups);
        float sum = 0.0f;
        int g;
        for (g = 0; g < n_groups; ++g) {
            int c0 = g * group_size;
            int c1 = c0 + group_size;
            int32_t acc;
            if (c1 > in_features) {
                c1 = in_features;
            }
            acc = nodus_dot_range_158(x_q, w_row, c0, c1);
            sum += (float)acc * row_g[g];
        }
        out[i] = sum * scale_x;
    }
}

void nodus_add_bias_f32(float* out, const float* bias, int n) {
    int i;
    if (out == NULL || bias == NULL || n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        out[i] += bias[i];
    }
}

void nodus_rmsnorm_f32(float* out, const float* x, const float* weight, int n, float eps) {
    float ss = 0.0f;
    float inv_rms;
    int i;
    if (out == NULL || x == NULL || n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    inv_rms = 1.0f / nodus_sqrtf((ss / (float)n) + eps);
    for (i = 0; i < n; ++i) {
        float w = (weight != NULL) ? weight[i] : 1.0f;
        out[i] = x[i] * inv_rms * w;
    }
}

void nodus_residual_add_f32(float* out, const float* a, const float* b, int n) {
    int i;
    if (out == NULL || a == NULL || b == NULL || n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void nodus_silu_mul_f32(float* out, const float* gate, const float* up, int n) {
    int i;
    if (out == NULL || gate == NULL || up == NULL || n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + nodus_expf(-g));
        out[i] = (g * sig) * up[i];
    }
}

void nodus_rope_f32(float* vec, int n_heads, int head_dim, int pos, float theta_base) {
    int half = head_dim >> 1;
    int h;
    if (vec == NULL || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return;
    }
    for (h = 0; h < n_heads; ++h) {
        float* v = vec + ((size_t)h * (size_t)head_dim);
        float freq = 1.0f;
        /* theta_base^(-2/head_dim) adım çarpanı: exp(-2*ln(theta_base)/head_dim) yerine pow adımını sadeleştir */
        int d;
        float inv_dim = -2.0f / (float)head_dim;
        /* log2(theta) tabanında adım: y = theta_base^(-2*d/head_dim) = exp(ln(theta) * (-2*d/head_dim)) */
        /* Base-step ile iteratif çarpım yerine freestanding küçük ln yakınsaması veya doğrudan sqrt-tabanlı step yok; theta genelde 10000/1000000 */
        /* Güvenli tam yol: kademeli frekans için binary pow(base, 2/head_dim) gerekirse log olmadan? */
        /* İpucu: her d için angle = pos / expf(ln_theta * (2d / head_dim)); ln(x) için freestanding logf yazalım! */
        (void)freq;
        (void)inv_dim;
        for (d = 0; d < half; ++d) {
            /* frekansı hesaplamak için theta_base^(-(2*d)/head_dim) */
            float t = theta_base;
            float p_val = (2.0f * (float)d) / (float)head_dim;
            /* Freestanding ln(theta_base): t = m * 2^k -> ln(t) = k*ln(2) + ln(m) */
            int k2 = 0;
            float m = t;
            float u, u2, ln_m, ln_t, inv_freq, s, c, x0, x1;
            while (m >= 1.41421356f) {
                m *= 0.5f;
                ++k2;
            }
            while (m < 0.70710678f) {
                m *= 2.0f;
                --k2;
            }
            u = (m - 1.0f) / (m + 1.0f);
            u2 = u * u;
            ln_m = 2.0f * u * (1.0f + u2 * (0.33333334f + u2 * (0.2f + u2 * 0.14285715f)));
            ln_t = (float)k2 * 0.69314718f + ln_m;
            inv_freq = nodus_expf(-p_val * ln_t);
            nodus_sincosf((float)pos * inv_freq, &s, &c);
            x0 = v[d];
            x1 = v[d + half];
            v[d]        = x0 * c - x1 * s;
            v[d + half] = x1 * c + x0 * s;
        }
    }
}

void nodus_softmax_f32(float* x, int n) {
    float max_val;
    float sum = 0.0f;
    float inv_sum;
    int i;
    if (x == NULL || n <= 0) {
        return;
    }
    max_val = x[0];
    for (i = 1; i < n; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    for (i = 0; i < n; ++i) {
        x[i] = nodus_expf(x[i] - max_val);
        sum += x[i];
    }
    inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

int nodus_attention_gqa_f32(float* out, const float* q,
                              float* k_cache, float* v_cache,
                              int n_heads, int n_kv_heads, int head_dim,
                              int pos, int max_seq_len,
                              const float* k_cur, const float* v_cur,
                              float* scores_scratch) {
    int kv_dim;
    int kv_mul;
    float scale;
    int h;
    int i;

    if (out == NULL || q == NULL || k_cache == NULL || v_cache == NULL ||
        k_cur == NULL || v_cur == NULL || scores_scratch == NULL) {
        return NODUS_ERR_NULL;
    }
    if (n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        pos < 0 || pos >= max_seq_len || (n_heads % n_kv_heads) != 0) {
        return NODUS_ERR_INVALID;
    }

    kv_dim = n_kv_heads * head_dim;
    kv_mul = n_heads / n_kv_heads;
    scale = 1.0f / nodus_sqrtf((float)head_dim);

    /* Mevcut adımı statik KV önbelleğine yaz */
    for (i = 0; i < kv_dim; ++i) {
        k_cache[(size_t)pos * (size_t)kv_dim + (size_t)i] = k_cur[i];
        v_cache[(size_t)pos * (size_t)kv_dim + (size_t)i] = v_cur[i];
    }

    for (h = 0; h < n_heads; ++h) {
        const float* qh = q + ((size_t)h * (size_t)head_dim);
        float* oh = out + ((size_t)h * (size_t)head_dim);
        int kv_h = h / kv_mul;
        int t;

        for (t = 0; t <= pos; ++t) {
            const float* kh = k_cache + ((size_t)t * (size_t)kv_dim) + ((size_t)kv_h * (size_t)head_dim);
            float dot = 0.0f;
            int d;
            for (d = 0; d < head_dim; ++d) {
                dot += qh[d] * kh[d];
            }
            scores_scratch[t] = dot * scale;
        }

        nodus_softmax_f32(scores_scratch, pos + 1);

        for (i = 0; i < head_dim; ++i) {
            oh[i] = 0.0f;
        }
        for (t = 0; t <= pos; ++t) {
            const float* vh = v_cache + ((size_t)t * (size_t)kv_dim) + ((size_t)kv_h * (size_t)head_dim);
            float w = scores_scratch[t];
            int d;
            for (d = 0; d < head_dim; ++d) {
                oh[d] += w * vh[d];
            }
        }
    }

    return NODUS_OK;
}

int nodus_layer_forward(const NodusModel* model, uint32_t layer_idx,
                        float* out, const float* in,
                        float* scratch_f32, int8_t* scratch_i8) {
    const NodusLayerDesc* desc;
    const uint8_t* w_ptr;
    int in_features;
    int out_features;
    int h_block;
    int has_bias = 0;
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

    if (model->header->version >= NODUS_FORMAT_VERSION_V3) {
        h_block = (int)(desc->hadamard_block_size & NODUS_V3_HBLOCK_MASK);
        has_bias = (desc->hadamard_block_size & NODUS_V3_FLAG_HAS_BIAS) != 0u;
    } else {
        h_block = (int)desc->hadamard_block_size;
    }

    {
        const float* smooth = NULL;
        if (model->smooth_offsets != NULL) {
            uint32_t off = nodus_read_u32_le(model->smooth_offsets + (size_t)layer_idx * 4u);
            if (off != 0u) {
                if ((off & 3u) != 0u || (uint64_t)off + (uint64_t)in_features * 4u > model->header->weights_offset)
                    return NODUS_ERR_INVALID;
                smooth = (const float*)((const uint8_t*)model->header + off);
            }
        }
        for (i = 0; i < in_features; ++i) {
            if (smooth != NULL && smooth[i] <= 0.0f) return NODUS_ERR_INVALID;
            scratch_f32[i] = smooth != NULL ? in[i] / smooth[i] : in[i];
        }
    }

    if (h_block > 1) {
        int rc = nodus_fwht_f32(scratch_f32, in_features, h_block);
        if (rc != NODUS_OK) {
            return rc;
        }
    }

    scale_x = nodus_quantize_activation_int8(scratch_i8, scratch_f32, in_features);

    if (model->header->version >= NODUS_FORMAT_VERSION_V3) {
        size_t scale_offset = 0u;
        size_t bias_offset = 0u;
        uint32_t k;
        int g = (int)model->group_size;
        for (k = 0u; k < layer_idx; ++k) {
            uint32_t k_in = model->layer_descs[k].in_features;
            uint32_t k_out = model->layer_descs[k].out_features;
            uint32_t n_grp = (model->group_size > 0u) ? ((k_in + model->group_size - 1u) / model->group_size) : 1u;
            scale_offset += (size_t)k_out * (size_t)n_grp;
            if ((model->layer_descs[k].hadamard_block_size & NODUS_V3_FLAG_HAS_BIAS) != 0u) {
                bias_offset += (size_t)k_out;
            }
        }
        if (g > 0 && g < in_features) {
            nodus_matmul_158_grouped(
                out, scratch_i8, w_ptr, in_features, out_features, g,
                model->scale_table + scale_offset, scale_x
            );
        } else {
            nodus_matmul_158_per_row(
                out, scratch_i8, w_ptr, in_features, out_features,
                model->scale_table + scale_offset, scale_x
            );
        }
        if (model->residual_table != NULL) {
            const uint8_t* rec = model->residual_table + (size_t)layer_idx * 16u;
            const uint8_t* base = (const uint8_t*)model->header;
            uint32_t count = nodus_read_u32_le(rec);
            if (count > 0u) {
                uint32_t idx_off = nodus_read_u32_le(rec + 4u);
                uint32_t scale_off = nodus_read_u32_le(rec + 8u);
                uint32_t weight_off = nodus_read_u32_le(rec + 12u);
                const float* scales = (const float*)(base + scale_off);
                const uint8_t* weights = base + weight_off;
                float residual_scale;
                uint32_t j, prev = 0u;
                int row_bytes;
                if (count > (uint32_t)in_features) return NODUS_ERR_INVALID;
                for (j = 0u; j < count; ++j) {
                    uint32_t col = nodus_read_u32_le(base + idx_off + (size_t)j * 4u);
                    if (col >= (uint32_t)in_features || (j > 0u && col <= prev)) return NODUS_ERR_INVALID;
                    prev = col;
                    /* Sorted indices allow gathering into the same scratch buffer. */
                    scratch_f32[j] = scratch_f32[col];
                }
                residual_scale = nodus_quantize_activation_int8(scratch_i8, scratch_f32, (int)count);
                row_bytes = ((int)count + 3) >> 2;
                for (i = 0; i < out_features; ++i) {
                    int32_t dot = nodus_dot_row_158(scratch_i8, weights + (size_t)i * (size_t)row_bytes, (int)count);
                    out[i] += (float)dot * (scales[i] * residual_scale);
                }
            }
        }
        if (has_bias && model->bias_table != NULL) {
            nodus_add_bias_f32(out, model->bias_table + bias_offset, out_features);
        }
    } else if (model->header->version == NODUS_FORMAT_VERSION_V2) {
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
