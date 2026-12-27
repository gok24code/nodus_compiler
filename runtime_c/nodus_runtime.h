#ifndef NODUS_RUNTIME_H
#define NODUS_RUNTIME_H

#include <stdint.h>
#include <stddef.h>

#define NODUS_MAGIC_NUMBER      0x4E4F4455u /* "NODU" */
#define NODUS_FORMAT_VERSION    1u          /* v1: per-tensor (katman başına 1 ölçek) */
#define NODUS_FORMAT_VERSION_V2 2u          /* v2: per-row (satır başına 1 ölçek) */
#define NODUS_FORMAT_VERSION_V4 4u /* v4: optional sparse residual plane */
#define NODUS_FORMAT_VERSION_V3 3u          /* v3: per-group + opsiyonel bias + transformer çekirdeği */

#define NODUS_V3_HBLOCK_MASK    0x0000FFFFu
#define NODUS_V3_FLAG_HAS_BIAS  (1u << 16)

#define NODUS_OK              0
#define NODUS_ERR_NULL       -1
#define NODUS_ERR_MAGIC      -2
#define NODUS_ERR_VERSION    -3
#define NODUS_ERR_NOMEM      -4
#define NODUS_ERR_INVALID    -5

/* 64-Byte Sabit Dosya Başlığı (backend/bit_packer.py::HEADER_STRUCT ile birebir) */
typedef struct __attribute__((packed)) {
    uint32_t magic_number;        /* 0x4E4F4455 ("NODU") */
    uint16_t version;             /* 1 */
    uint16_t quant_mode;          /* 1: ternary 1.58b, 2: ternary 1.58b + online FWHT */
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t vocab_size;
    uint32_t seq_len;
    uint32_t hadamard_block_size; /* 0 = rotasyon yok, >0 = varsayılan 2^k FWHT bloğu */
    uint32_t layer_desc_offset;   /* Dosya başından NodusLayerDesc[] tablosuna offset */
    uint32_t weights_offset;      /* Dosya başından 32-bayt hizalı ağırlıklara offset */
    uint8_t  reserved[20];
} NodusHeader;

/* 16-Byte Katman Tanımlayıcı (backend/bit_packer.py::LAYER_DESC_STRUCT ile birebir) */
typedef struct __attribute__((packed)) {
    uint32_t in_features;
    uint32_t out_features;
    uint32_t weight_offset;       /* packed_weights başından 32-bayt hizalı offset */
    uint32_t hadamard_block_size; /* 0 = rotasyon yok, >0 = 2^k FWHT blok boyutu */
} NodusLayerDesc;

/* Derleme zamanında ikili yapı boyutlarını doğrula (C99 uyumlu) */
typedef char nodus_header_size_must_be_64[(sizeof(NodusHeader) == 64) ? 1 : -1];
typedef char nodus_layer_desc_size_must_be_16[(sizeof(NodusLayerDesc) == 16) ? 1 : -1];

/* Dinamik bellek (malloc) kullanmayan statik çalışma alanı */
typedef struct {
    float*   x;              /* Aktif token vektörü [dim] */
    float*   xb;             /* Geçici ara tampon [dim] */
    float*   hb;             /* FFN gizli katman tamponu [hidden_dim] */
    int8_t*  xq;             /* Kuantalanmış INT8 giriş tamponu [dim] */
    float*   logits;         /* Çıkış olasılık vektörü [vocab_size] */
} NodusArena;

typedef struct {
    const NodusHeader*    header;
    const float*          scale_table;
    const NodusLayerDesc* layer_descs;
    const uint8_t*        packed_weights;
    const float*          bias_table;
    uint32_t              group_size;
    const uint8_t*        residual_table;
    const uint8_t*        smooth_offsets;
} NodusModel;

int   nodus_init(NodusModel* model, const uint8_t* flash_base_ptr);
int   nodus_arena_init(NodusArena* arena, uint8_t* buffer, size_t buffer_size,
                       const NodusHeader* header);
int   nodus_fwht_f32(float* x, int n, int block_size);
float nodus_quantize_activation_int8(int8_t* x_q, const float* x, int n);
void  nodus_matmul_158(float* out, const int8_t* x_q, const uint8_t* w_packed,
                       int in_features, int out_features, float gamma, float scale_x);
void  nodus_matmul_158_per_row(float* out, const int8_t* x_q, const uint8_t* w_packed,
                               int in_features, int out_features,
                               const float* row_gammas, float scale_x);
void  nodus_matmul_158_grouped(float* out, const int8_t* x_q, const uint8_t* w_packed,
                               int in_features, int out_features, int group_size,
                               const float* group_gammas, float scale_x);
void  nodus_add_bias_f32(float* out, const float* bias, int n);
void  nodus_rmsnorm_f32(float* out, const float* x, const float* weight, int n, float eps);
void  nodus_residual_add_f32(float* out, const float* a, const float* b, int n);
void  nodus_silu_mul_f32(float* out, const float* gate, const float* up, int n);
void  nodus_rope_f32(float* vec, int n_heads, int head_dim, int pos, float theta_base);
void  nodus_softmax_f32(float* x, int n);
int   nodus_attention_gqa_f32(float* out, const float* q,
                              float* k_cache, float* v_cache,
                              int n_heads, int n_kv_heads, int head_dim,
                              int pos, int max_seq_len,
                              const float* k_cur, const float* v_cur,
                              float* scores_scratch);
int   nodus_layer_forward(const NodusModel* model, uint32_t layer_idx,
                          float* out, const float* in,
                          float* scratch_f32, int8_t* scratch_i8);

#endif /* NODUS_RUNTIME_H */
