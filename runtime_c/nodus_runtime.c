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
        hdr->version != NODUS_FORMAT_VERSION_V4 &&
        hdr->version != NODUS_FORMAT_VERSION_V5) {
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

    if (hdr->version >= NODUS_FORMAT_VERSION_V4) {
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
        if ((desc->hadamard_block_size & NODUS_V5_FLAG_COL_MAJOR) != 0u) {
            int col_bytes = (out_features + 3) >> 2;
            int n_groups = (g > 0 && g < in_features) ? ((in_features + g - 1) / g) : 1;
            const float* scales = model->scale_table + scale_offset;
            int j;
            for (i = 0; i < out_features; ++i) {
                out[i] = 0.0f;
            }
            for (j = 0; j < in_features; ++j) {
                float x_val = (float)scratch_i8[j] * scale_x;
                const uint8_t* w_col = w_ptr + (size_t)j * (size_t)col_bytes;
                int grp = (g > 0 && g < in_features) ? (j / g) : 0;
                for (i = 0; i < out_features; ++i) {
                    uint8_t packed = w_col[i >> 2];
                    uint8_t w = (uint8_t)((packed >> ((i & 3) << 1)) & 0x03u);
                    if (w == 1u) {
                        out[i] += x_val * scales[(size_t)i * (size_t)n_groups + (size_t)grp];
                    } else if (w == 2u) {
                        out[i] -= x_val * scales[(size_t)i * (size_t)n_groups + (size_t)grp];
                    }
                }
            }
        } else if (g > 0 && g < in_features) {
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

/* =========================================================================
 * v5 3-Katmanlı MCU Bellek Hiyerarşisi (CPU <-> SRAM <-> Depolama)
 * ========================================================================= */

static int nodus_mem_storage_read_cb(void* ctx, uint32_t offset, void* dst, size_t len) {
    const NodusMemStorageCtx* m = (const NodusMemStorageCtx*)ctx;
    uint8_t* out = (uint8_t*)dst;
    size_t i;
    if (m == NULL || m->data == NULL || out == NULL) {
        return NODUS_ERR_NULL;
    }
    if ((size_t)offset > m->size || len > m->size - (size_t)offset) {
        return NODUS_ERR_IO;
    }
    for (i = 0u; i < len; ++i) {
        out[i] = m->data[(size_t)offset + i];
    }
    return NODUS_OK;
}

void nodus_storage_init_mem(NodusStorage* st, NodusMemStorageCtx* ctx,
                            const uint8_t* data, size_t size) {
    if (st == NULL || ctx == NULL) {
        return;
    }
    ctx->data = data;
    ctx->size = size;
    st->read_at = nodus_mem_storage_read_cb;
    st->ctx = ctx;
    st->bytes_read = 0u;
    st->read_calls = 0u;
}

int nodus_storage_read(NodusStorage* st, uint32_t offset, void* dst, size_t len) {
    int rc;
    if (st == NULL || st->read_at == NULL || (dst == NULL && len > 0u)) {
        return NODUS_ERR_NULL;
    }
    if (len == 0u) {
        return NODUS_OK;
    }
    rc = st->read_at(st->ctx, offset, dst, len);
    if (rc == NODUS_OK) {
        st->bytes_read += (uint64_t)len;
        st->read_calls += 1u;
    }
    return rc;
}

void nodus_exec_config_default(NodusExecConfig* cfg) {
    if (cfg == NULL) {
        return;
    }
    cfg->ffn_active_ratio = 1.0f;
    cfg->ffn_min_active = 16u;
    cfg->ffn_gate_threshold = 0.0f;
    cfg->early_exit_delta_tol = 0.0f;
    cfg->early_exit_min_blocks = 1u;
}

static size_t nodus_paged_min_slab(uint32_t dim, uint32_t hidden_dim) {
    uint32_t max_d = (dim > hidden_dim) ? dim : hidden_dim;
    size_t a = ((size_t)(max_d + 3u) >> 2) + 64u;
    size_t b = (size_t)dim * sizeof(float);
    return nodus_align4(a > b ? a : b);
}

size_t nodus_paged_sram_bytes(const NodusHeader* hdr, const NodusTransformerHeader* tf,
                              uint32_t max_seq_len, size_t weight_slab_bytes) {
    size_t dim, hidden_dim, n_heads, n_kv_heads, head_dim, kv_dim, n_blocks, max_d, seq_cap;
    size_t slab, meta_bytes, act_bytes, kv_data_each, kv_scale_each, kv_total;

    if (hdr == NULL || tf == NULL) {
        return 0u;
    }
    dim = (size_t)tf->dim;
    hidden_dim = (size_t)tf->hidden_dim;
    n_heads = (size_t)(hdr->n_heads > 0u ? hdr->n_heads : 1u);
    n_kv_heads = (size_t)(tf->n_kv_heads > 0u ? tf->n_kv_heads : n_heads);
    head_dim = (size_t)(tf->head_dim > 0u ? tf->head_dim : (dim / n_heads));
    kv_dim = n_kv_heads * head_dim;
    n_blocks = (size_t)(tf->n_blocks > 0u ? tf->n_blocks : 1u);
    max_d = (dim > hidden_dim) ? dim : hidden_dim;
    seq_cap = (size_t)(max_seq_len > 0u ? max_seq_len : hdr->seq_len);

    slab = nodus_paged_min_slab(tf->dim, tf->hidden_dim);
    if (weight_slab_bytes > slab) {
        slab = nodus_align4(weight_slab_bytes);
    }

    meta_bytes = nodus_align4((size_t)hdr->n_layers * sizeof(NodusLayerIndex))
               + nodus_align4(n_blocks * sizeof(NodusBlockDesc));

    act_bytes = dim * sizeof(float)
              + dim * sizeof(float)
              + dim * sizeof(float)
              + (n_heads * head_dim) * sizeof(float)
              + kv_dim * sizeof(float)
              + kv_dim * sizeof(float)
              + hidden_dim * sizeof(float)
              + nodus_align4(hidden_dim * sizeof(uint16_t))
              + max_d * sizeof(float)
              + nodus_align4(max_d * sizeof(int8_t))
              + seq_cap * sizeof(float);

    kv_data_each = nodus_align4(n_blocks * seq_cap * kv_dim);
    kv_scale_each = n_blocks * seq_cap * n_kv_heads * sizeof(float);
    kv_total = 2u * (kv_data_each + kv_scale_each);

    return meta_bytes + act_bytes + kv_total + slab;
}

int nodus_paged_init(NodusPagedRuntime* rt, NodusStorage* storage,
                     uint8_t* sram_buf, size_t sram_size,
                     uint32_t max_seq_len, size_t weight_slab_bytes) {
    uint32_t tf_off;
    size_t needed;
    size_t offset = 0u;
    size_t dim, hidden_dim, n_heads, n_kv_heads, head_dim, kv_dim, n_blocks, max_d, seq_cap;
    size_t slab, kv_data_each, kv_scale_each;
    uint32_t i;
    uint32_t scale_cursor;
    uint32_t bias_cursor;
    int rc;

    if (rt == NULL || storage == NULL || sram_buf == NULL) {
        return NODUS_ERR_NULL;
    }

    rc = nodus_storage_read(storage, 0u, &rt->hdr, sizeof(NodusHeader));
    if (rc != NODUS_OK) {
        return rc;
    }
    if (rt->hdr.magic_number != NODUS_MAGIC_NUMBER) {
        return NODUS_ERR_MAGIC;
    }
    if (rt->hdr.version != NODUS_FORMAT_VERSION_V5) {
        return NODUS_ERR_VERSION;
    }

    rt->group_size = nodus_read_u32_le(rt->hdr.reserved);
    rt->bias_table_offset = nodus_read_u32_le(rt->hdr.reserved + 4u);
    rt->residual_table_offset = nodus_read_u32_le(rt->hdr.reserved + 8u);
    rt->smooth_table_offset = nodus_read_u32_le(rt->hdr.reserved + 12u);
    tf_off = nodus_read_u32_le(rt->hdr.reserved + 16u);
    if (tf_off == 0u) {
        return NODUS_ERR_INVALID;
    }

    rc = nodus_storage_read(storage, tf_off, &rt->tf, sizeof(NodusTransformerHeader));
    if (rc != NODUS_OK) {
        return rc;
    }
    if (rt->tf.n_blocks == 0u || rt->tf.dim == 0u || rt->tf.hidden_dim == 0u || rt->tf.vocab_size == 0u) {
        return NODUS_ERR_INVALID;
    }

    seq_cap = (size_t)(max_seq_len > 0u ? max_seq_len : rt->hdr.seq_len);
    slab = nodus_paged_min_slab(rt->tf.dim, rt->tf.hidden_dim);
    if (weight_slab_bytes > slab) {
        slab = nodus_align4(weight_slab_bytes);
    }

    needed = nodus_paged_sram_bytes(&rt->hdr, &rt->tf, (uint32_t)seq_cap, slab);
    if (needed > sram_size) {
        return NODUS_ERR_NOMEM;
    }

    rt->storage = storage;
    rt->max_seq_len = (uint32_t)seq_cap;
    rt->weight_slab_bytes = slab;
    rt->sram_used_bytes = needed;

    dim = (size_t)rt->tf.dim;
    hidden_dim = (size_t)rt->tf.hidden_dim;
    n_heads = (size_t)(rt->hdr.n_heads > 0u ? rt->hdr.n_heads : 1u);
    n_kv_heads = (size_t)(rt->tf.n_kv_heads > 0u ? rt->tf.n_kv_heads : n_heads);
    head_dim = (size_t)(rt->tf.head_dim > 0u ? rt->tf.head_dim : (dim / n_heads));
    kv_dim = n_kv_heads * head_dim;
    n_blocks = (size_t)rt->tf.n_blocks;
    max_d = (dim > hidden_dim) ? dim : hidden_dim;
    kv_data_each = nodus_align4(n_blocks * seq_cap * kv_dim);
    kv_scale_each = n_blocks * seq_cap * n_kv_heads * sizeof(float);

    rt->layer_index = (NodusLayerIndex*)(sram_buf + offset);
    offset += nodus_align4((size_t)rt->hdr.n_layers * sizeof(NodusLayerIndex));
    rt->blocks = (NodusBlockDesc*)(sram_buf + offset);
    offset += nodus_align4(n_blocks * sizeof(NodusBlockDesc));

    rt->x = (float*)(sram_buf + offset);
    offset += dim * sizeof(float);
    rt->xb = (float*)(sram_buf + offset);
    offset += dim * sizeof(float);
    rt->xb2 = (float*)(sram_buf + offset);
    offset += dim * sizeof(float);
    rt->q = (float*)(sram_buf + offset);
    offset += (n_heads * head_dim) * sizeof(float);
    rt->k = (float*)(sram_buf + offset);
    offset += kv_dim * sizeof(float);
    rt->v = (float*)(sram_buf + offset);
    offset += kv_dim * sizeof(float);
    rt->hb = (float*)(sram_buf + offset);
    offset += hidden_dim * sizeof(float);
    rt->active_idx = (uint16_t*)(sram_buf + offset);
    offset += nodus_align4(hidden_dim * sizeof(uint16_t));
    rt->scratch_f32 = (float*)(sram_buf + offset);
    offset += max_d * sizeof(float);
    rt->scratch_i8 = (int8_t*)(sram_buf + offset);
    offset += nodus_align4(max_d * sizeof(int8_t));
    rt->scores = (float*)(sram_buf + offset);
    offset += seq_cap * sizeof(float);

    rt->k_cache_i8 = (int8_t*)(sram_buf + offset);
    offset += kv_data_each;
    rt->v_cache_i8 = (int8_t*)(sram_buf + offset);
    offset += kv_data_each;
    rt->k_cache_scales = (float*)(sram_buf + offset);
    offset += kv_scale_each;
    rt->v_cache_scales = (float*)(sram_buf + offset);
    offset += kv_scale_each;

    rt->weight_slab = sram_buf + offset;

    rc = nodus_storage_read(storage, rt->tf.blocks_offset, rt->blocks,
                            n_blocks * sizeof(NodusBlockDesc));
    if (rc != NODUS_OK) {
        return rc;
    }

    scale_cursor = (uint32_t)sizeof(NodusHeader);
    bias_cursor = rt->bias_table_offset;
    for (i = 0u; i < rt->hdr.n_layers; ++i) {
        NodusLayerDesc desc;
        uint32_t n_grp;
        rc = nodus_storage_read(storage,
                                rt->hdr.layer_desc_offset + i * (uint32_t)sizeof(NodusLayerDesc),
                                &desc, sizeof(NodusLayerDesc));
        if (rc != NODUS_OK) {
            return rc;
        }
        n_grp = (rt->group_size > 0u)
              ? ((desc.in_features + rt->group_size - 1u) / rt->group_size)
              : 1u;
        rt->layer_index[i].in_features = desc.in_features;
        rt->layer_index[i].out_features = desc.out_features;
        rt->layer_index[i].weight_abs_offset = rt->hdr.weights_offset + desc.weight_offset;
        rt->layer_index[i].scale_abs_offset = scale_cursor;
        rt->layer_index[i].h_flags = desc.hadamard_block_size;
        scale_cursor += desc.out_features * n_grp * (uint32_t)sizeof(float);

        if ((desc.hadamard_block_size & NODUS_V3_FLAG_HAS_BIAS) != 0u && rt->bias_table_offset != 0u) {
            rt->layer_index[i].bias_abs_offset = bias_cursor;
            bias_cursor += desc.out_features * (uint32_t)sizeof(float);
        } else {
            rt->layer_index[i].bias_abs_offset = 0u;
        }
    }

    return NODUS_OK;
}

static int nodus_paged_prepare_input(NodusPagedRuntime* rt, uint32_t layer_idx,
                                     const float* in, float* out_scale_x) {
    const NodusLayerIndex* li = &rt->layer_index[layer_idx];
    int in_f = (int)li->in_features;
    int h_block = (int)(li->h_flags & NODUS_V3_HBLOCK_MASK);
    int i;
    int rc;

    if (rt->smooth_table_offset != 0u) {
        uint32_t smooth_off = 0u;
        rc = nodus_storage_read(rt->storage, rt->smooth_table_offset + layer_idx * 4u,
                                &smooth_off, 4u);
        if (rc != NODUS_OK) {
            return rc;
        }
        if (smooth_off != 0u) {
            float* sm = (float*)rt->weight_slab;
            rc = nodus_storage_read(rt->storage, smooth_off, sm, (size_t)in_f * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            for (i = 0; i < in_f; ++i) {
                rt->scratch_f32[i] = in[i] / sm[i];
            }
        } else {
            for (i = 0; i < in_f; ++i) {
                rt->scratch_f32[i] = in[i];
            }
        }
    } else {
        for (i = 0; i < in_f; ++i) {
            rt->scratch_f32[i] = in[i];
        }
    }

    if (h_block > 1) {
        rc = nodus_fwht_f32(rt->scratch_f32, in_f, h_block);
        if (rc != NODUS_OK) {
            return rc;
        }
    }

    *out_scale_x = nodus_quantize_activation_int8(rt->scratch_i8, rt->scratch_f32, in_f);
    return NODUS_OK;
}

static int nodus_paged_linear_dense(NodusPagedRuntime* rt, uint32_t layer_idx,
                                    float* out, const float* in) {
    const NodusLayerIndex* li = &rt->layer_index[layer_idx];
    int in_f = (int)li->in_features;
    int out_f = (int)li->out_features;
    int g = (int)rt->group_size;
    int n_groups = (g > 0 && g < in_f) ? ((in_f + g - 1) / g) : 1;
    size_t row_bytes = (size_t)((in_f + 3) >> 2);
    size_t scale_row_bytes = (size_t)n_groups * sizeof(float);
    size_t per_row_need = row_bytes + scale_row_bytes;
    int tile_rows;
    float scale_x = 0.0f;
    int r0;
    int rc;

    rc = nodus_paged_prepare_input(rt, layer_idx, in, &scale_x);
    if (rc != NODUS_OK) {
        return rc;
    }

    tile_rows = (int)(rt->weight_slab_bytes / (per_row_need > 0u ? per_row_need : 1u));
    if (tile_rows < 1) {
        tile_rows = 1;
    }

    for (r0 = 0; r0 < out_f; r0 += tile_rows) {
        int count = out_f - r0;
        uint8_t* w_tile;
        float* s_tile;
        if (count > tile_rows) {
            count = tile_rows;
        }
        w_tile = rt->weight_slab;
        s_tile = (float*)(rt->weight_slab + nodus_align4((size_t)count * row_bytes));
        if ((size_t)((uint8_t*)s_tile - rt->weight_slab) + (size_t)count * scale_row_bytes > rt->weight_slab_bytes) {
            count = 1;
            s_tile = (float*)(rt->weight_slab + nodus_align4(row_bytes));
        }

        rc = nodus_storage_read(rt->storage,
                                li->weight_abs_offset + (uint32_t)((size_t)r0 * row_bytes),
                                w_tile, (size_t)count * row_bytes);
        if (rc != NODUS_OK) {
            return rc;
        }
        rc = nodus_storage_read(rt->storage,
                                li->scale_abs_offset + (uint32_t)((size_t)r0 * scale_row_bytes),
                                s_tile, (size_t)count * scale_row_bytes);
        if (rc != NODUS_OK) {
            return rc;
        }

        if (n_groups > 1) {
            nodus_matmul_158_grouped(out + r0, rt->scratch_i8, w_tile,
                                     in_f, count, g, s_tile, scale_x);
        } else {
            nodus_matmul_158_per_row(out + r0, rt->scratch_i8, w_tile,
                                     in_f, count, s_tile, scale_x);
        }
    }

    if (rt->residual_table_offset != 0u) {
        uint32_t rec[4];
        rc = nodus_storage_read(rt->storage, rt->residual_table_offset + layer_idx * 16u, rec, 16u);
        if (rc != NODUS_OK) {
            return rc;
        }
        if (rec[0] > 0u) {
            uint32_t k_sal = rec[0];
            uint32_t idx_off = rec[1];
            uint32_t sc_off = rec[2];
            uint32_t wt_off = rec[3];
            uint32_t j;
            float res_scale;
            size_t res_row_bytes = (size_t)((k_sal + 3u) >> 2);
            for (j = 0u; j < k_sal; ++j) {
                uint32_t col = 0u;
                rc = nodus_storage_read(rt->storage, idx_off + j * 4u, &col, 4u);
                if (rc != NODUS_OK) {
                    return rc;
                }
                rt->scratch_f32[j] = rt->scratch_f32[col];
            }
            res_scale = nodus_quantize_activation_int8(rt->scratch_i8, rt->scratch_f32, (int)k_sal);
            for (r0 = 0; r0 < out_f; ++r0) {
                float sc_r = 0.0f;
                int32_t dot;
                rc = nodus_storage_read(rt->storage, sc_off + (uint32_t)r0 * 4u, &sc_r, 4u);
                if (rc != NODUS_OK) {
                    return rc;
                }
                rc = nodus_storage_read(rt->storage, wt_off + (uint32_t)((size_t)r0 * res_row_bytes),
                                        rt->weight_slab, res_row_bytes);
                if (rc != NODUS_OK) {
                    return rc;
                }
                dot = nodus_dot_row_158(rt->scratch_i8, rt->weight_slab, (int)k_sal);
                out[r0] += (float)dot * (sc_r * res_scale);
            }
        }
    }

    if (li->bias_abs_offset != 0u) {
        int b_tile = (int)(rt->weight_slab_bytes / sizeof(float));
        if (b_tile < 1) {
            b_tile = 1;
        }
        for (r0 = 0; r0 < out_f; r0 += b_tile) {
            int count = out_f - r0;
            if (count > b_tile) {
                count = b_tile;
            }
            rc = nodus_storage_read(rt->storage, li->bias_abs_offset + (uint32_t)r0 * 4u,
                                    rt->weight_slab, (size_t)count * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            nodus_add_bias_f32(out + r0, (const float*)rt->weight_slab, count);
        }
    }

    return NODUS_OK;
}

static uint32_t nodus_select_active_neurons(const float* vals, uint32_t n,
                                            float active_ratio, uint32_t min_active,
                                            float gate_thresh, uint16_t* active_idx_out) {
    uint32_t target_k;
    float max_abs = 0.0f;
    float lo, hi, mid;
    uint32_t i, iter;
    uint32_t gt_count = 0u;
    uint32_t out_n = 0u;
    uint32_t ties_allowed;

    if (active_ratio >= 1.0f && gate_thresh <= 0.0f) {
        for (i = 0u; i < n; ++i) {
            active_idx_out[i] = (uint16_t)i;
        }
        return n;
    }

    target_k = (uint32_t)((float)n * active_ratio + 0.5f);
    if (target_k < min_active) {
        target_k = min_active;
    }
    if (target_k > n) {
        target_k = n;
    }

    for (i = 0u; i < n; ++i) {
        float a = vals[i] < 0.0f ? -vals[i] : vals[i];
        if (a > max_abs) {
            max_abs = a;
        }
    }

    lo = 0.0f;
    hi = max_abs;
    for (iter = 0u; iter < 24u; ++iter) {
        uint32_t cnt = 0u;
        mid = 0.5f * (lo + hi);
        for (i = 0u; i < n; ++i) {
            float a = vals[i] < 0.0f ? -vals[i] : vals[i];
            if (a >= mid) {
                ++cnt;
            }
        }
        if (cnt > target_k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    mid = hi;
    if (gate_thresh > mid) {
        uint32_t above_thresh = 0u;
        for (i = 0u; i < n; ++i) {
            float a = vals[i] < 0.0f ? -vals[i] : vals[i];
            if (a >= gate_thresh) {
                ++above_thresh;
            }
        }
        if (above_thresh >= min_active) {
            mid = gate_thresh;
            if (above_thresh < target_k) {
                target_k = above_thresh;
            }
        }
    }

    for (i = 0u; i < n; ++i) {
        float a = vals[i] < 0.0f ? -vals[i] : vals[i];
        if (a > mid) {
            ++gt_count;
        }
    }
    ties_allowed = (target_k > gt_count) ? (target_k - gt_count) : 0u;

    for (i = 0u; i < n && out_n < target_k; ++i) {
        float a = vals[i] < 0.0f ? -vals[i] : vals[i];
        if (a > mid) {
            active_idx_out[out_n++] = (uint16_t)i;
        } else if (a == mid && ties_allowed > 0u) {
            active_idx_out[out_n++] = (uint16_t)i;
            --ties_allowed;
        }
    }
    return out_n;
}

static int nodus_paged_ffn_sparse(NodusPagedRuntime* rt, const NodusBlockDesc* blk,
                                  const float* in_norm, float* out_vec,
                                  const NodusExecConfig* cfg, NodusExecStats* stats) {
    uint32_t dim = rt->tf.dim;
    uint32_t hidden_dim = rt->tf.hidden_dim;
    const NodusLayerIndex* up_li = &rt->layer_index[blk->up_proj];
    const NodusLayerIndex* down_li = &rt->layer_index[blk->down_proj];
    uint32_t n_active;
    uint32_t a, i;
    float scale_x_up = 0.0f;
    int g = (int)rt->group_size;
    int n_grp_up = (g > 0 && g < (int)dim) ? (((int)dim + g - 1) / g) : 1;
    size_t up_row_bytes = (size_t)((dim + 3u) >> 2);
    size_t up_scale_bytes = (size_t)n_grp_up * sizeof(float);
    int rc;

    rc = nodus_paged_linear_dense(rt, blk->gate_proj, rt->hb, in_norm);
    if (rc != NODUS_OK) {
        return rc;
    }
    for (i = 0u; i < hidden_dim; ++i) {
        float v = rt->hb[i];
        rt->hb[i] = v / (1.0f + nodus_expf(-v));
    }

    n_active = nodus_select_active_neurons(rt->hb, hidden_dim,
                                           cfg->ffn_active_ratio,
                                           cfg->ffn_min_active,
                                           cfg->ffn_gate_threshold,
                                           rt->active_idx);
    if (stats != NULL) {
        stats->ffn_neurons_total += (uint64_t)hidden_dim;
        stats->ffn_neurons_executed += (uint64_t)n_active;
        stats->ffn_neurons_skipped += (uint64_t)(hidden_dim - n_active);
    }

    rc = nodus_paged_prepare_input(rt, blk->up_proj, in_norm, &scale_x_up);
    if (rc != NODUS_OK) {
        return rc;
    }
    for (a = 0u; a < n_active; ++a) {
        uint32_t j = (uint32_t)rt->active_idx[a];
        uint8_t* w_row = rt->weight_slab;
        float* s_row = (float*)(rt->weight_slab + nodus_align4(up_row_bytes));
        float up_val = 0.0f;

        rc = nodus_storage_read(rt->storage,
                                up_li->weight_abs_offset + (uint32_t)((size_t)j * up_row_bytes),
                                w_row, up_row_bytes);
        if (rc != NODUS_OK) {
            return rc;
        }
        rc = nodus_storage_read(rt->storage,
                                up_li->scale_abs_offset + (uint32_t)((size_t)j * up_scale_bytes),
                                s_row, up_scale_bytes);
        if (rc != NODUS_OK) {
            return rc;
        }

        if (n_grp_up > 1) {
            int grp;
            float sum = 0.0f;
            for (grp = 0; grp < n_grp_up; ++grp) {
                int c0 = grp * g;
                int c1 = c0 + g;
                int32_t acc;
                if (c1 > (int)dim) {
                    c1 = (int)dim;
                }
                acc = nodus_dot_range_158(rt->scratch_i8, w_row, c0, c1);
                sum += (float)acc * s_row[grp];
            }
            up_val = sum * scale_x_up;
        } else {
            int32_t acc = nodus_dot_row_158(rt->scratch_i8, w_row, (int)dim);
            up_val = (float)acc * (s_row[0] * scale_x_up);
        }

        if (up_li->bias_abs_offset != 0u) {
            float b_j = 0.0f;
            rc = nodus_storage_read(rt->storage, up_li->bias_abs_offset + j * 4u, &b_j, 4u);
            if (rc != NODUS_OK) {
                return rc;
            }
            up_val += b_j;
        }
        rt->hb[j] *= up_val;
    }

    if ((down_li->h_flags & NODUS_V5_FLAG_COL_MAJOR) != 0u) {
        size_t col_bytes = (size_t)((dim + 3u) >> 2);
        int n_grp_dn = (g > 0 && g < (int)hidden_dim) ? (((int)hidden_dim + g - 1) / g) : 1;

        for (i = 0u; i < dim; ++i) {
            out_vec[i] = 0.0f;
        }

        if (n_grp_dn == 1) {
            for (a = 0u; a < n_active; ++a) {
                uint32_t j = (uint32_t)rt->active_idx[a];
                float h_j = rt->hb[j];
                rc = nodus_storage_read(rt->storage,
                                        down_li->weight_abs_offset + (uint32_t)((size_t)j * col_bytes),
                                        rt->weight_slab, col_bytes);
                if (rc != NODUS_OK) {
                    return rc;
                }
                for (i = 0u; i < dim; ++i) {
                    uint8_t packed = rt->weight_slab[i >> 2];
                    uint8_t w = (uint8_t)((packed >> ((i & 3u) << 1)) & 0x03u);
                    if (w == 1u) {
                        out_vec[i] += h_j;
                    } else if (w == 2u) {
                        out_vec[i] -= h_j;
                    }
                }
            }
            rc = nodus_storage_read(rt->storage, down_li->scale_abs_offset,
                                    rt->weight_slab, (size_t)dim * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            for (i = 0u; i < dim; ++i) {
                out_vec[i] *= ((const float*)rt->weight_slab)[i];
            }
        } else {
            uint32_t cursor = 0u;
            while (cursor < n_active) {
                int cur_grp = (int)rt->active_idx[cursor] / g;
                for (i = 0u; i < dim; ++i) {
                    rt->scratch_f32[i] = 0.0f;
                }
                while (cursor < n_active && ((int)rt->active_idx[cursor] / g) == cur_grp) {
                    uint32_t j = (uint32_t)rt->active_idx[cursor];
                    float h_j = rt->hb[j];
                    rc = nodus_storage_read(rt->storage,
                                            down_li->weight_abs_offset + (uint32_t)((size_t)j * col_bytes),
                                            rt->weight_slab, col_bytes);
                    if (rc != NODUS_OK) {
                        return rc;
                    }
                    for (i = 0u; i < dim; ++i) {
                        uint8_t packed = rt->weight_slab[i >> 2];
                        uint8_t w = (uint8_t)((packed >> ((i & 3u) << 1)) & 0x03u);
                        if (w == 1u) {
                            rt->scratch_f32[i] += h_j;
                        } else if (w == 2u) {
                            rt->scratch_f32[i] -= h_j;
                        }
                    }
                    ++cursor;
                }
                for (i = 0u; i < dim; ++i) {
                    float sc_ig = 0.0f;
                    uint32_t sc_off = down_li->scale_abs_offset
                                    + (uint32_t)(((size_t)i * (size_t)n_grp_dn + (size_t)cur_grp) * sizeof(float));
                    rc = nodus_storage_read(rt->storage, sc_off, &sc_ig, sizeof(float));
                    if (rc != NODUS_OK) {
                        return rc;
                    }
                    out_vec[i] += rt->scratch_f32[i] * sc_ig;
                }
            }
        }

        if (down_li->bias_abs_offset != 0u) {
            rc = nodus_storage_read(rt->storage, down_li->bias_abs_offset,
                                    rt->weight_slab, (size_t)dim * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            nodus_add_bias_f32(out_vec, (const float*)rt->weight_slab, (int)dim);
        }
    } else {
        uint32_t cursor = 0u;
        for (i = 0u; i < hidden_dim; ++i) {
            if (cursor < n_active && (uint32_t)rt->active_idx[cursor] == i) {
                ++cursor;
            } else {
                rt->hb[i] = 0.0f;
            }
        }
        rc = nodus_paged_linear_dense(rt, blk->down_proj, out_vec, rt->hb);
        if (rc != NODUS_OK) {
            return rc;
        }
    }

    return NODUS_OK;
}

static void nodus_attention_gqa_i8(NodusPagedRuntime* rt, uint32_t block_idx, uint32_t pos) {
    uint32_t n_heads = rt->hdr.n_heads > 0u ? rt->hdr.n_heads : 1u;
    uint32_t n_kv_heads = rt->tf.n_kv_heads > 0u ? rt->tf.n_kv_heads : n_heads;
    uint32_t head_dim = rt->tf.head_dim;
    uint32_t kv_dim = n_kv_heads * head_dim;
    uint32_t kv_mul = n_heads / n_kv_heads;
    uint32_t seq_cap = rt->max_seq_len;
    size_t blk_data_base = (size_t)block_idx * (size_t)seq_cap * (size_t)kv_dim;
    size_t blk_scale_base = (size_t)block_idx * (size_t)seq_cap * (size_t)n_kv_heads;
    float inv_sqrt_d = 1.0f / nodus_sqrtf((float)head_dim);
    uint32_t kv_h, h, t, d;

    for (kv_h = 0u; kv_h < n_kv_heads; ++kv_h) {
        size_t pos_off = blk_data_base + (size_t)pos * (size_t)kv_dim + (size_t)kv_h * (size_t)head_dim;
        size_t sc_off = blk_scale_base + (size_t)pos * (size_t)n_kv_heads + (size_t)kv_h;
        rt->k_cache_scales[sc_off] = nodus_quantize_activation_int8(
            rt->k_cache_i8 + pos_off, rt->k + (size_t)kv_h * (size_t)head_dim, (int)head_dim
        );
        rt->v_cache_scales[sc_off] = nodus_quantize_activation_int8(
            rt->v_cache_i8 + pos_off, rt->v + (size_t)kv_h * (size_t)head_dim, (int)head_dim
        );
    }

    for (h = 0u; h < n_heads; ++h) {
        const float* qh = rt->q + (size_t)h * (size_t)head_dim;
        float* oh = rt->xb + (size_t)h * (size_t)head_dim;
        uint32_t kh_idx = h / kv_mul;

        for (t = 0u; t <= pos; ++t) {
            size_t pos_off = blk_data_base + (size_t)t * (size_t)kv_dim + (size_t)kh_idx * (size_t)head_dim;
            size_t sc_off = blk_scale_base + (size_t)t * (size_t)n_kv_heads + (size_t)kh_idx;
            const int8_t* kh = rt->k_cache_i8 + pos_off;
            float dot = 0.0f;
            for (d = 0u; d < head_dim; ++d) {
                dot += qh[d] * (float)kh[d];
            }
            rt->scores[t] = dot * (rt->k_cache_scales[sc_off] * inv_sqrt_d);
        }

        nodus_softmax_f32(rt->scores, (int)(pos + 1u));

        for (d = 0u; d < head_dim; ++d) {
            oh[d] = 0.0f;
        }
        for (t = 0u; t <= pos; ++t) {
            size_t pos_off = blk_data_base + (size_t)t * (size_t)kv_dim + (size_t)kh_idx * (size_t)head_dim;
            size_t sc_off = blk_scale_base + (size_t)t * (size_t)n_kv_heads + (size_t)kh_idx;
            const int8_t* vh = rt->v_cache_i8 + pos_off;
            float w = rt->scores[t] * rt->v_cache_scales[sc_off];
            for (d = 0u; d < head_dim; ++d) {
                oh[d] += w * (float)vh[d];
            }
        }
    }
}

static uint64_t nodus_estimate_dense_token_bytes(const NodusPagedRuntime* rt) {
    uint64_t total = 0u;
    uint32_t i;
    uint32_t g = rt->group_size;
    total += (uint64_t)rt->tf.dim + 4u;
    for (i = 0u; i < rt->hdr.n_layers; ++i) {
        const NodusLayerIndex* li = &rt->layer_index[i];
        uint32_t n_grp = (g > 0u && g < li->in_features) ? ((li->in_features + g - 1u) / g) : 1u;
        uint64_t w_bytes = ((li->h_flags & NODUS_V5_FLAG_COL_MAJOR) != 0u)
                         ? (uint64_t)li->in_features * (uint64_t)((li->out_features + 3u) >> 2)
                         : (uint64_t)li->out_features * (uint64_t)((li->in_features + 3u) >> 2);
        total += w_bytes + (uint64_t)li->out_features * (uint64_t)n_grp * 4u;
        if (li->bias_abs_offset != 0u) {
            total += (uint64_t)li->out_features * 4u;
        }
    }
    for (i = 0u; i < rt->tf.n_blocks; ++i) {
        if (rt->blocks[i].attn_norm_offset != 0u) {
            total += (uint64_t)rt->tf.dim * 4u;
        }
        if (rt->blocks[i].ffn_norm_offset != 0u) {
            total += (uint64_t)rt->tf.dim * 4u;
        }
    }
    if (rt->tf.final_norm_offset != 0u) {
        total += (uint64_t)rt->tf.dim * 4u;
    }
    if (rt->tf.lm_head_data_offset != 0u) {
        total += (uint64_t)rt->tf.vocab_size * ((uint64_t)rt->tf.dim + 4u);
    }
    return total;
}

int nodus_paged_forward_token(NodusPagedRuntime* rt, uint32_t token_id, uint32_t pos,
                              const NodusExecConfig* cfg_in,
                              float* logits_out, uint32_t* argmax_token_out,
                              NodusExecStats* stats_out) {
    NodusExecConfig cfg;
    NodusExecStats local_stats;
    uint64_t bytes_before;
    uint32_t calls_before;
    uint32_t dim, vocab_size, b, i;
    int rc;

    if (rt == NULL || rt->storage == NULL) {
        return NODUS_ERR_NULL;
    }
    if (token_id >= rt->tf.vocab_size || pos >= rt->max_seq_len) {
        return NODUS_ERR_INVALID;
    }

    if (cfg_in != NULL) {
        cfg = *cfg_in;
    } else {
        nodus_exec_config_default(&cfg);
    }

    local_stats.storage_bytes_read = 0u;
    local_stats.dense_bytes_baseline = nodus_estimate_dense_token_bytes(rt);
    local_stats.storage_read_calls = 0u;
    local_stats.ffn_neurons_total = 0u;
    local_stats.ffn_neurons_executed = 0u;
    local_stats.ffn_neurons_skipped = 0u;
    local_stats.blocks_executed = 0u;
    local_stats.blocks_skipped = 0u;
    local_stats.sram_used_bytes = rt->sram_used_bytes;

    bytes_before = rt->storage->bytes_read;
    calls_before = rt->storage->read_calls;

    dim = rt->tf.dim;
    vocab_size = rt->tf.vocab_size;

    if (rt->tf.embed_data_offset != 0u && rt->tf.embed_scales_offset != 0u) {
        float emb_scale = 0.0f;
        int8_t* emb_i8 = (int8_t*)rt->weight_slab;
        rc = nodus_storage_read(rt->storage, rt->tf.embed_scales_offset + token_id * 4u,
                                &emb_scale, 4u);
        if (rc != NODUS_OK) {
            return rc;
        }
        rc = nodus_storage_read(rt->storage, rt->tf.embed_data_offset + token_id * dim,
                                emb_i8, (size_t)dim);
        if (rc != NODUS_OK) {
            return rc;
        }
        for (i = 0u; i < dim; ++i) {
            rt->x[i] = (float)emb_i8[i] * emb_scale;
        }
    } else {
        for (i = 0u; i < dim; ++i) {
            rt->x[i] = 0.0f;
        }
    }

    for (b = 0u; b < rt->tf.n_blocks; ++b) {
        const NodusBlockDesc* blk = &rt->blocks[b];
        float norm_before = 0.0f;
        float delta_norm = 0.0f;

        if (cfg.early_exit_delta_tol > 0.0f && b >= cfg.early_exit_min_blocks) {
            for (i = 0u; i < dim; ++i) {
                norm_before += rt->x[i] * rt->x[i];
            }
        }

        if (blk->attn_norm_offset != 0u) {
            rc = nodus_storage_read(rt->storage, blk->attn_norm_offset,
                                    rt->weight_slab, (size_t)dim * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            nodus_rmsnorm_f32(rt->xb, rt->x, (const float*)rt->weight_slab,
                              (int)dim, rt->tf.rms_norm_eps);
        } else {
            nodus_rmsnorm_f32(rt->xb, rt->x, NULL, (int)dim, rt->tf.rms_norm_eps);
        }

        rc = nodus_paged_linear_dense(rt, blk->q_proj, rt->q, rt->xb);
        if (rc != NODUS_OK) return rc;
        rc = nodus_paged_linear_dense(rt, blk->k_proj, rt->k, rt->xb);
        if (rc != NODUS_OK) return rc;
        rc = nodus_paged_linear_dense(rt, blk->v_proj, rt->v, rt->xb);
        if (rc != NODUS_OK) return rc;

        nodus_rope_f32(rt->q, (int)rt->hdr.n_heads, (int)rt->tf.head_dim,
                       (int)pos, rt->tf.rope_theta);
        nodus_rope_f32(rt->k, (int)rt->tf.n_kv_heads, (int)rt->tf.head_dim,
                       (int)pos, rt->tf.rope_theta);
        nodus_attention_gqa_i8(rt, b, pos);

        rc = nodus_paged_linear_dense(rt, blk->o_proj, rt->xb2, rt->xb);
        if (rc != NODUS_OK) return rc;
        nodus_residual_add_f32(rt->x, rt->x, rt->xb2, (int)dim);

        if (blk->ffn_norm_offset != 0u) {
            rc = nodus_storage_read(rt->storage, blk->ffn_norm_offset,
                                    rt->weight_slab, (size_t)dim * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            nodus_rmsnorm_f32(rt->xb, rt->x, (const float*)rt->weight_slab,
                              (int)dim, rt->tf.rms_norm_eps);
        } else {
            nodus_rmsnorm_f32(rt->xb, rt->x, NULL, (int)dim, rt->tf.rms_norm_eps);
        }

        rc = nodus_paged_ffn_sparse(rt, blk, rt->xb, rt->xb2, &cfg, &local_stats);
        if (rc != NODUS_OK) return rc;
        nodus_residual_add_f32(rt->x, rt->x, rt->xb2, (int)dim);
        local_stats.blocks_executed += 1u;

        if (cfg.early_exit_delta_tol > 0.0f && b >= cfg.early_exit_min_blocks && b + 1u < rt->tf.n_blocks) {
            for (i = 0u; i < dim; ++i) {
                delta_norm += rt->xb2[i] * rt->xb2[i];
            }
            if (norm_before > 1e-12f &&
                nodus_sqrtf(delta_norm / norm_before) < cfg.early_exit_delta_tol) {
                local_stats.blocks_skipped = rt->tf.n_blocks - (b + 1u);
                break;
            }
        }
    }

    if (rt->tf.final_norm_offset != 0u) {
        rc = nodus_storage_read(rt->storage, rt->tf.final_norm_offset,
                                rt->weight_slab, (size_t)dim * sizeof(float));
        if (rc != NODUS_OK) {
            return rc;
        }
        nodus_rmsnorm_f32(rt->xb, rt->x, (const float*)rt->weight_slab,
                          (int)dim, rt->tf.rms_norm_eps);
    } else {
        nodus_rmsnorm_f32(rt->xb, rt->x, NULL, (int)dim, rt->tf.rms_norm_eps);
    }

    if (rt->tf.lm_head_data_offset != 0u && rt->tf.lm_head_scales_offset != 0u) {
        size_t per_tok = (size_t)dim + sizeof(float);
        uint32_t chunk_rows = (uint32_t)(rt->weight_slab_bytes / per_tok);
        uint32_t v0;
        uint32_t best_tok = 0u;
        float best_val = -1e30f;

        if (chunk_rows < 1u) {
            chunk_rows = 1u;
        }
        for (v0 = 0u; v0 < vocab_size; v0 += chunk_rows) {
            uint32_t cnt = vocab_size - v0;
            int8_t* w_chunk;
            float* s_chunk;
            uint32_t r;
            if (cnt > chunk_rows) {
                cnt = chunk_rows;
            }
            w_chunk = (int8_t*)rt->weight_slab;
            s_chunk = (float*)(rt->weight_slab + nodus_align4((size_t)cnt * (size_t)dim));
            if ((size_t)((uint8_t*)s_chunk - rt->weight_slab) + (size_t)cnt * sizeof(float) > rt->weight_slab_bytes) {
                cnt = 1u;
                s_chunk = (float*)(rt->weight_slab + nodus_align4((size_t)dim));
            }
            rc = nodus_storage_read(rt->storage,
                                    rt->tf.lm_head_data_offset + v0 * dim,
                                    w_chunk, (size_t)cnt * (size_t)dim);
            if (rc != NODUS_OK) {
                return rc;
            }
            rc = nodus_storage_read(rt->storage,
                                    rt->tf.lm_head_scales_offset + v0 * 4u,
                                    s_chunk, (size_t)cnt * sizeof(float));
            if (rc != NODUS_OK) {
                return rc;
            }
            for (r = 0u; r < cnt; ++r) {
                const int8_t* w_row = w_chunk + (size_t)r * (size_t)dim;
                float dot = 0.0f;
                float logit;
                for (i = 0u; i < dim; ++i) {
                    dot += rt->xb[i] * (float)w_row[i];
                }
                logit = dot * s_chunk[r];
                if (logits_out != NULL) {
                    logits_out[v0 + r] = logit;
                }
                if ((v0 + r) == 0u || logit > best_val) {
                    best_val = logit;
                    best_tok = v0 + r;
                }
            }
        }
        if (argmax_token_out != NULL) {
            *argmax_token_out = best_tok;
        }
    }

    local_stats.storage_bytes_read = rt->storage->bytes_read - bytes_before;
    local_stats.storage_read_calls = rt->storage->read_calls - calls_before;
    if (stats_out != NULL) {
        *stats_out = local_stats;
    }

    return NODUS_OK;
}
