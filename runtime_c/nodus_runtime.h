#ifndef NODUS_RUNTIME_H
#define NODUS_RUNTIME_H

#include <stdint.h>
#include <stddef.h>

/* 64-Byte Sabit Dosya Başlığı (Python struct.pack ile birebir aynı hizalama) */
typedef struct __attribute__((packed)) {
    uint32_t magic_number;   /* 0x4E4F4455 ("NODU") */
    uint16_t version;
    uint16_t quant_mode;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t vocab_size;
    uint32_t seq_len;
    uint8_t  reserved[32];
} NodusHeader;

/* Dinamik bellek (malloc) kullanmayan statik çalışma alanı */
typedef struct {
    float*   x;              /* Aktif token vektörü [dim] */
    float*   xb;             /* Geçici ara tampon [dim] */
    float*   hb;             /* FFN gizli katman tamponu [hidden_dim] */
    int8_t*  xq;             /* Kuantalanmış INT8 giriş tamponu [dim] */
    float*   logits;         /* Çıkış olasılık vektörü [vocab_size] */
} NodusArena;

typedef struct {
    const NodusHeader* header;
    const float*       scale_table;
    const uint8_t*     packed_weights;
} NodusModel;

int  nodus_init(NodusModel* model, const uint8_t* flash_base_ptr);
void nodus_matmul_158(float* out, const int8_t* x_q, const uint8_t* w_packed,
                      int in_features, int out_features, float gamma, float scale_x);

#endif /* NODUS_RUNTIME_H */