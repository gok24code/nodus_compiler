#ifndef NODUS_HOST_H
#define NODUS_HOST_H

#include <stdint.h>
#include <stddef.h>
#include "nodus_runtime.h"

#ifdef _WIN32
#  define NODUS_API __declspec(dllexport)
#else
#  define NODUS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t version;
    uint32_t quant_mode;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_blocks;
    uint32_t vocab_size;
    uint32_t seq_len;
    uint32_t group_size;
    uint32_t is_transformer;
    uint32_t tf_flags;
    uint32_t first_in_features;
    uint32_t last_out_features;
    uint64_t file_size_bytes;
    uint64_t sram_bytes_default;
} NodusFileInfo;

typedef struct NodusHostMLP NodusHostMLP;
typedef struct NodusHostLLM NodusHostLLM;

NODUS_API int nodus_host_inspect_file(const char* path, uint32_t max_seq_len,
                                      size_t weight_slab_bytes, NodusFileInfo* info_out);

NODUS_API NodusHostMLP* nodus_host_mlp_open(const char* path);
NODUS_API int nodus_host_mlp_forward(NodusHostMLP* handle,
                                     const float* in, int in_len,
                                     float* out, int out_len);
NODUS_API void nodus_host_mlp_close(NodusHostMLP* handle);

NODUS_API NodusHostLLM* nodus_host_llm_open(const char* path, uint32_t max_seq_len,
                                            size_t weight_slab_bytes);
NODUS_API int nodus_host_llm_step(NodusHostLLM* handle,
                                  uint32_t token_id, uint32_t pos,
                                  float ffn_active_ratio, uint32_t ffn_min_active,
                                  float early_exit_delta_tol,
                                  float* logits_out, uint32_t* argmax_out,
                                  NodusExecStats* stats_out);
NODUS_API void nodus_host_llm_reset_kv(NodusHostLLM* handle);
NODUS_API size_t nodus_host_llm_sram_bytes(const NodusHostLLM* handle);
NODUS_API void nodus_host_llm_close(NodusHostLLM* handle);

#ifdef __cplusplus
}
#endif

#endif /* NODUS_HOST_H */
