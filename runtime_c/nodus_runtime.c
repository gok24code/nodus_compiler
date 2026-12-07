#include "nodus_runtime.h"

int nodus_init(NodusModel* model, const uint8_t* flash_base_ptr) {
    /* TODO 1: flash_base_ptr adresini NodusHeader olarak oku ve magic_number kontrolü yap */
    /* TODO 2: scale_table ve packed_weights pointer'larını header boyutuna göre hizala */
    return 0;
}

void nodus_matmul_158(float* out, const int8_t* x_q, const uint8_t* w_packed,
                      int in_features, int out_features, float gamma, float scale_x) {
    /* TODO 1: Her çıkış satırı i (0 .. out_features-1) için int32_t acc = 0 başlat */
    /* TODO 2: w_packed dizisinden gelen her baytın 4 adet 2-bit parçasını çöz:
               - 0b01 ise acc += x_q[j]
               - 0b10 ise acc -= x_q[j]
               - 0b00 ise atla */
    /* TODO 3: Satır sonunda out[i] = (float)acc * gamma * scale_x hesapla */
}