#include <math.h>
#include <stdio.h>

#include "fp8mx.h"

static void print_fp8_samples(void) {
    const float xs[] = {1.0f, 448.0f, 1000.0f, 0.001953125f, -3.14159f, 57344.0f, 1e9f};
    printf("  x            E4M3FN(code,decoded)       E5M2(code,decoded)\n");
    for (size_t i = 0; i < sizeof(xs) / sizeof(xs[0]); i++) {
        uint8_t c4 = fp8_e4m3_encode(xs[i]);
        uint8_t c5 = fp8_e5m2_encode(xs[i]);
        printf("  %-12g 0x%02X  %-11.6g        0x%02X  %.6g\n", (double)xs[i], (unsigned)c4,
               (double)fp8_e4m3_decode(c4), (unsigned)c5, (double)fp8_e5m2_decode(c5));
    }
}

static void print_e2m1_samples(void) {
    const float xs[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.5f, -0.75f};
    printf("\n  E2M1 round-to-nearest-even (ties go to the even 4-bit code):\n");
    for (size_t i = 0; i < sizeof(xs) / sizeof(xs[0]); i++) {
        uint8_t c = e2m1_encode(xs[i]);
        printf("    %6.2f -> code %u (0x%X) -> %6.2f\n", (double)xs[i], (unsigned)c, (unsigned)c,
               (double)e2m1_decode(c));
    }
}

static void print_mxfp4_block(void) {
    float x[MXFP4_BLOCK];
    for (int i = 0; i < MXFP4_BLOCK; i++) {
        x[i] = 5.5f * sinf(0.7f * (float)i + 0.2f); /* deterministic, spans [-5.5, 5.5] */
    }
    uint8_t packed[MXFP4_BLOCK / 2];
    uint8_t scale = 0;
    mxfp4_quant_block(x, MXFP4_BLOCK, packed, &scale);
    float s = e8m0_decode(scale);

    float out[MXFP4_BLOCK];
    mxfp4_dequant_block(packed, MXFP4_BLOCK, scale, out);

    double worst_rel = 0.0, worst_abs = 0.0;
    for (int i = 0; i < MXFP4_BLOCK; i++) {
        double ax = fabs((double)x[i]);
        double e = fabs((double)out[i] - (double)x[i]);
        if (ax >= (double)s) {
            if (e / ax > worst_rel) worst_rel = e / ax;
        } else if (e > worst_abs) {
            worst_abs = e;
        }
    }
    printf("\n  MXFP4 block (32 elements -> 1 E8M0 scale byte + 16 packed bytes = 4.25 bit/elem):\n");
    printf("    e8m0 scale code = %u  -> scale = %.6g (2^%d)\n", (unsigned)scale, (double)s, (int)scale - 127);
    printf("    packed =");
    for (int i = 0; i < MXFP4_BLOCK / 2; i++) printf(" %02X", (unsigned)packed[i]);
    printf("\n    worst rel err (|x| >= scale) = %.4f  (E2M1 1-bit mantissa bound ~0.20)\n", worst_rel);
    printf("    worst abs err (|x| <  scale) = %.4f (%.3f * scale)\n", worst_abs, worst_abs / (double)s);
    printf("    first 8: ");
    for (int i = 0; i < 8; i++) printf("%.4f->%.4f  ", (double)x[i], (double)out[i]);
    printf("\n");
}

int main(void) {
    printf("[fp8-mx] scalar FP8 formats (bias 7 for E4M3FN, bias 15 for E5M2):\n");
    print_fp8_samples();
    print_e2m1_samples();
    print_mxfp4_block();
    return 0;
}
