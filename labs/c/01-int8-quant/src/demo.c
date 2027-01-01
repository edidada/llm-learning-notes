#include "quant.h"

#include <stdio.h>

int main(void) {
    float x[8] = {0.10f, -0.25f, 0.50f, -0.75f, 1.00f, -1.25f, 0.30f, -0.05f};

    int8_t q8[8];
    float s8 = 0.0f;
    float y8[8];
    quantize_group_int8(x, q8, &s8, 8);
    dequantize_group_int8(q8, s8, y8, 8);
    printf("[int8] scale=%.6f\n", s8);
    for (int i = 0; i < 8; i++) {
        printf("  x=%.3f q=%d dequant=%.4f\n", x[i], (int)q8[i], y8[i]);
    }

    uint8_t packed[4];
    float s4 = 0.0f;
    float y4[8];
    quantize_group_int4(x, packed, &s4, 8);
    dequantize_group_int4(packed, s4, y4, 8);
    printf("[int4] scale=%.6f packed bytes: %02x %02x %02x %02x\n", s4, packed[0], packed[1], packed[2], packed[3]);
    for (int i = 0; i < 8; i++) {
        printf("  x=%.3f dequant=%.4f\n", x[i], y4[i]);
    }
    return 0;
}
