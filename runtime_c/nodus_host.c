#include "nodus_host.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t host_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

typedef struct {
    FILE* fp;
} NodusFileStorageCtx;

static int nodus_file_storage_read_cb(void* ctx, uint32_t offset, void* dst, size_t len) {
    NodusFileStorageCtx* fctx = (NodusFileStorageCtx*)ctx;
    if (fctx == NULL || fctx->fp == NULL || (dst == NULL && len > 0u)) {
        return NODUS_ERR_NULL;
    }
    if (fseek(fctx->fp, (long)offset, SEEK_SET) != 0) {
        return NODUS_ERR_IO;
    }
    if (len > 0u && fread(dst, 1u, len, fctx->fp) != len) {
        return NODUS_ERR_IO;
    }
    return NODUS_OK;
}

NODUS_API int nodus_host_inspect_file(const char* path, uint32_t max_seq_len,
                                      size_t weight_slab_bytes, NodusFileInfo* info_out) {
    FILE* fp;
    NodusHeader hdr;
    long fsize;
    NodusLayerDesc first_desc;
    NodusLayerDesc last_desc;

    if (path == NULL || info_out == NULL) {
        return NODUS_ERR_NULL;
    }
    memset(info_out, 0, sizeof(*info_out));

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NODUS_ERR_IO;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NODUS_ERR_IO;
    }
    fsize = ftell(fp);
    if (fsize < (long)sizeof(NodusHeader)) {
        fclose(fp);
        return NODUS_ERR_INVALID;
    }
    if (fseek(fp, 0L, SEEK_SET) != 0 || fread(&hdr, 1u, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return NODUS_ERR_IO;
    }
    if (hdr.magic_number != NODUS_MAGIC_NUMBER) {
        fclose(fp);
        return NODUS_ERR_MAGIC;
    }
    if (hdr.version < NODUS_FORMAT_VERSION || hdr.version > NODUS_FORMAT_VERSION_V5) {
        fclose(fp);
        return NODUS_ERR_VERSION;
    }

    info_out->version = hdr.version;
    info_out->quant_mode = hdr.quant_mode;
    info_out->dim = hdr.dim;
    info_out->hidden_dim = hdr.hidden_dim;
    info_out->n_layers = hdr.n_layers;
    info_out->n_heads = hdr.n_heads;
    info_out->vocab_size = hdr.vocab_size;
    info_out->seq_len = hdr.seq_len;
    info_out->file_size_bytes = (uint64_t)fsize;

    if (hdr.version >= NODUS_FORMAT_VERSION_V3) {
        info_out->group_size = host_read_u32_le(hdr.reserved);
    }

    if (hdr.layer_desc_offset != 0u && hdr.n_layers > 0u) {
        if (fseek(fp, (long)hdr.layer_desc_offset, SEEK_SET) == 0 &&
            fread(&first_desc, 1u, sizeof(first_desc), fp) == sizeof(first_desc)) {
            info_out->first_in_features = first_desc.in_features;
        }
        if (fseek(fp, (long)(hdr.layer_desc_offset + (hdr.n_layers - 1u) * (uint32_t)sizeof(NodusLayerDesc)), SEEK_SET) == 0 &&
            fread(&last_desc, 1u, sizeof(last_desc), fp) == sizeof(last_desc)) {
            info_out->last_out_features = last_desc.out_features;
        }
    }

    if (hdr.version == NODUS_FORMAT_VERSION_V5) {
        uint32_t tf_off = host_read_u32_le(hdr.reserved + 16u);
        NodusTransformerHeader tf;
        if (tf_off != 0u &&
            fseek(fp, (long)tf_off, SEEK_SET) == 0 &&
            fread(&tf, 1u, sizeof(tf), fp) == sizeof(tf)) {
            uint32_t seq_cap = (max_seq_len > 0u) ? max_seq_len : (hdr.seq_len < 128u ? hdr.seq_len : 128u);
            size_t slab = (weight_slab_bytes > 0u) ? weight_slab_bytes : 4096u;
            info_out->is_transformer = 1u;
            info_out->n_blocks = tf.n_blocks;
            info_out->n_kv_heads = tf.n_kv_heads;
            info_out->head_dim = tf.head_dim;
            info_out->vocab_size = tf.vocab_size;
            info_out->dim = tf.dim;
            info_out->hidden_dim = tf.hidden_dim;
            info_out->tf_flags = tf.flags;
            info_out->sram_bytes_default = (uint64_t)nodus_paged_sram_bytes(&hdr, &tf, seq_cap, slab);
        }
    } else {
        size_t x_b = (size_t)hdr.dim * sizeof(float);
        size_t xb_b = (size_t)hdr.dim * sizeof(float);
        size_t hb_b = (size_t)hdr.hidden_dim * sizeof(float);
        size_t xq_b = ((size_t)hdr.dim + 3u) & ~(size_t)3u;
        size_t lg_b = (size_t)hdr.vocab_size * sizeof(float);
        info_out->sram_bytes_default = (uint64_t)(x_b + xb_b + hb_b + xq_b + lg_b);
    }

    fclose(fp);
    return NODUS_OK;
}

/* ========================= MLP Host Handle ========================= */

struct NodusHostMLP {
    uint8_t*   file_buf;
    size_t     file_size;
    NodusModel model;
    uint32_t   max_dim;
    float*     buf_a;
    float*     buf_b;
    float*     scratch_f32;
    int8_t*    scratch_i8;
};

NODUS_API NodusHostMLP* nodus_host_mlp_open(const char* path) {
    FILE* fp;
    long fsize;
    NodusHostMLP* h;
    uint32_t i;

    if (path == NULL) {
        return NULL;
    }
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    fsize = ftell(fp);
    if (fsize <= 0 || fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }

    h = (NodusHostMLP*)calloc(1u, sizeof(NodusHostMLP));
    if (h == NULL) {
        fclose(fp);
        return NULL;
    }
    h->file_size = (size_t)fsize;
    h->file_buf = (uint8_t*)malloc(h->file_size);
    if (h->file_buf == NULL || fread(h->file_buf, 1u, h->file_size, fp) != h->file_size) {
        fclose(fp);
        nodus_host_mlp_close(h);
        return NULL;
    }
    fclose(fp);

    if (nodus_init(&h->model, h->file_buf) != NODUS_OK) {
        nodus_host_mlp_close(h);
        return NULL;
    }

    h->max_dim = h->model.header->dim > h->model.header->hidden_dim
               ? h->model.header->dim : h->model.header->hidden_dim;
    for (i = 0u; i < h->model.header->n_layers; ++i) {
        if (h->model.layer_descs[i].in_features > h->max_dim) {
            h->max_dim = h->model.layer_descs[i].in_features;
        }
        if (h->model.layer_descs[i].out_features > h->max_dim) {
            h->max_dim = h->model.layer_descs[i].out_features;
        }
    }

    h->buf_a = (float*)calloc((size_t)h->max_dim, sizeof(float));
    h->buf_b = (float*)calloc((size_t)h->max_dim, sizeof(float));
    h->scratch_f32 = (float*)calloc((size_t)h->max_dim, sizeof(float));
    h->scratch_i8 = (int8_t*)calloc((size_t)h->max_dim, sizeof(int8_t));
    if (h->buf_a == NULL || h->buf_b == NULL || h->scratch_f32 == NULL || h->scratch_i8 == NULL) {
        nodus_host_mlp_close(h);
        return NULL;
    }

    return h;
}

NODUS_API int nodus_host_mlp_forward(NodusHostMLP* h,
                                     const float* in, int in_len,
                                     float* out, int out_len) {
    uint32_t i;
    uint32_t n_layers;
    float* cur_in;
    float* cur_out;
    uint32_t final_out_dim;

    if (h == NULL || in == NULL || out == NULL) {
        return NODUS_ERR_NULL;
    }
    n_layers = h->model.header->n_layers;
    if (n_layers == 0u || (uint32_t)in_len != h->model.layer_descs[0].in_features) {
        return NODUS_ERR_INVALID;
    }
    final_out_dim = h->model.layer_descs[n_layers - 1u].out_features;
    if ((uint32_t)out_len < final_out_dim) {
        return NODUS_ERR_NOMEM;
    }

    memcpy(h->buf_a, in, (size_t)in_len * sizeof(float));
    cur_in = h->buf_a;
    cur_out = h->buf_b;

    for (i = 0u; i < n_layers; ++i) {
        int rc = nodus_layer_forward(&h->model, i, cur_out, cur_in,
                                     h->scratch_f32, h->scratch_i8);
        if (rc != NODUS_OK) {
            return rc;
        }
        /* Ara katmanlarda ReLU yok — saf lineer zincir veya kullanıcı aktivasyonu;
         * TinyML MLP modellerinde gizli katmanlar arası ReLU'yu dışarıdan seçilebilir tutmak için
         * saf katman zinciri çalıştırılır. */
        {
            float* tmp = cur_in;
            cur_in = cur_out;
            cur_out = tmp;
        }
    }

    memcpy(out, cur_in, (size_t)final_out_dim * sizeof(float));
    return (int)final_out_dim;
}

NODUS_API void nodus_host_mlp_close(NodusHostMLP* h) {
    if (h == NULL) {
        return;
    }
    free(h->file_buf);
    free(h->buf_a);
    free(h->buf_b);
    free(h->scratch_f32);
    free(h->scratch_i8);
    free(h);
}

/* ========================= v5 Paged LLM Host Handle ========================= */

struct NodusHostLLM {
    NodusFileStorageCtx fctx;
    NodusStorage        storage;
    uint8_t*            sram_buf;
    size_t              sram_size;
    NodusPagedRuntime   rt;
};

NODUS_API NodusHostLLM* nodus_host_llm_open(const char* path, uint32_t max_seq_len,
                                            size_t weight_slab_bytes) {
    NodusHostLLM* h;
    NodusFileInfo info;
    size_t slab;
    uint32_t seq_cap;

    if (path == NULL) {
        return NULL;
    }
    slab = (weight_slab_bytes > 0u) ? weight_slab_bytes : 4096u;
    if (nodus_host_inspect_file(path, max_seq_len, slab, &info) != NODUS_OK || !info.is_transformer) {
        return NULL;
    }
    seq_cap = (max_seq_len > 0u) ? max_seq_len : (info.seq_len < 128u ? info.seq_len : 128u);

    h = (NodusHostLLM*)calloc(1u, sizeof(NodusHostLLM));
    if (h == NULL) {
        return NULL;
    }
    h->fctx.fp = fopen(path, "rb");
    if (h->fctx.fp == NULL) {
        free(h);
        return NULL;
    }

    h->storage.read_at = nodus_file_storage_read_cb;
    h->storage.ctx = &h->fctx;
    h->storage.bytes_read = 0u;
    h->storage.read_calls = 0u;

    h->sram_size = (size_t)info.sram_bytes_default;
    h->sram_buf = (uint8_t*)calloc(1u, h->sram_size);
    if (h->sram_buf == NULL) {
        fclose(h->fctx.fp);
        free(h);
        return NULL;
    }

    if (nodus_paged_init(&h->rt, &h->storage, h->sram_buf, h->sram_size, seq_cap, slab) != NODUS_OK) {
        nodus_host_llm_close(h);
        return NULL;
    }
    return h;
}

NODUS_API int nodus_host_llm_step(NodusHostLLM* h,
                                  uint32_t token_id, uint32_t pos,
                                  float ffn_active_ratio, uint32_t ffn_min_active,
                                  float early_exit_delta_tol,
                                  float* logits_out, uint32_t* argmax_out,
                                  NodusExecStats* stats_out) {
    NodusExecConfig cfg;
    if (h == NULL) {
        return NODUS_ERR_NULL;
    }
    nodus_exec_config_default(&cfg);
    cfg.ffn_active_ratio = (ffn_active_ratio > 0.0f && ffn_active_ratio <= 1.0f) ? ffn_active_ratio : 1.0f;
    cfg.ffn_min_active = (ffn_min_active > 0u) ? ffn_min_active : 16u;
    cfg.early_exit_delta_tol = (early_exit_delta_tol > 0.0f) ? early_exit_delta_tol : 0.0f;
    cfg.early_exit_min_blocks = 1u;
    return nodus_paged_forward_token(&h->rt, token_id, pos, &cfg,
                                     logits_out, argmax_out, stats_out);
}

NODUS_API void nodus_host_llm_reset_kv(NodusHostLLM* h) {
    size_t kv_data_bytes;
    size_t kv_scale_bytes;
    if (h == NULL) {
        return;
    }
    kv_data_bytes = (size_t)h->rt.tf.n_blocks * (size_t)h->rt.max_seq_len
                  * (size_t)h->rt.tf.n_kv_heads * (size_t)h->rt.tf.head_dim;
    kv_scale_bytes = (size_t)h->rt.tf.n_blocks * (size_t)h->rt.max_seq_len
                   * (size_t)h->rt.tf.n_kv_heads * sizeof(float);
    memset(h->rt.k_cache_i8, 0, kv_data_bytes);
    memset(h->rt.v_cache_i8, 0, kv_data_bytes);
    memset(h->rt.k_cache_scales, 0, kv_scale_bytes);
    memset(h->rt.v_cache_scales, 0, kv_scale_bytes);
}

NODUS_API size_t nodus_host_llm_sram_bytes(const NodusHostLLM* h) {
    return (h != NULL) ? h->rt.sram_used_bytes : 0u;
}

NODUS_API void nodus_host_llm_close(NodusHostLLM* h) {
    if (h == NULL) {
        return;
    }
    if (h->fctx.fp != NULL) {
        fclose(h->fctx.fp);
    }
    free(h->sram_buf);
    free(h);
}
