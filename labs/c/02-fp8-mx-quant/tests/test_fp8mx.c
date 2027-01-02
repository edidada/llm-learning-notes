#include <math.h>
#include <stdio.h>
#include <string.h>

#include "fp8mx.h"

static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_fail++;                                                        \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                \
    do {                                                                                     \
        double _a = (double)(a), _b = (double)(b);                                           \
        if (!(fabs(_a - _b) <= (double)(tol))) {                                             \
            fprintf(stderr, "FAIL %s:%d: %s=%.9g vs %s=%.9g (tol %g)\n", __FILE__, __LINE__, \
                    #a, _a, #b, _b, (double)(tol));                                          \
            g_fail++;                                                                        \
        }                                                                                    \
    } while (0)

static void test_e4m3_table(void) {
    CHECK_NEAR(fp8_e4m3_decode(0x38), 1.0, 0.0);          /* 0_0111_000 */
    CHECK_NEAR(fp8_e4m3_decode(0xB8), -1.0, 0.0);
    CHECK_NEAR(fp8_e4m3_decode(0x7E), 448.0, 0.0);        /* max finite: (1+6/8)*2^8 */
    CHECK_NEAR(fp8_e4m3_decode(0x01), ldexp(1.0, -9), 0.0);   /* min subnormal 2^-9 */
    CHECK_NEAR(fp8_e4m3_decode(0x08), ldexp(1.0, -6), 0.0);   /* min normal 2^-6 */
    CHECK(isnan(fp8_e4m3_decode(0x7F)));
    CHECK(isnan(fp8_e4m3_decode(0xFF)));
    CHECK(fp8_e4m3_decode(0x00) == 0.0f);
    /* NaN is the ONLY non-finite encoding: 0x7F/0xFF; 448 is finite */
    CHECK(!isinf(fp8_e4m3_decode(0x7E)));
    CHECK(!isinf(fp8_e4m3_decode(0xFE)));
}

static void test_e4m3_roundtrip_and_rounding(void) {
    /* every finite magnitude code (0x00..0x7E) survives decode -> encode unchanged */
    int bad = 0;
    for (int c = 0; c <= 0x7E; c++) {
        float v = fp8_e4m3_decode((uint8_t)c);
        if (fp8_e4m3_encode(v) != (uint8_t)c) bad++;
    }
    CHECK(bad == 0);
    CHECK(fp8_e4m3_encode(-1.0f) == 0xB8);
    CHECK(fp8_e4m3_encode(1000.0f) == 0x7E);   /* saturate to +448 */
    CHECK(fp8_e4m3_encode(-1000.0f) == 0xFE);  /* saturate to -448 */
    CHECK(fp8_e4m3_encode(NAN) == 0x7F);

    /* round-to-nearest-even in the [1,2) binade: spacing 0.125 */
    CHECK(fp8_e4m3_encode(1.0625f) == 0x38);   /* tie 1.0(even,0x38) vs 1.125(0x39) -> 0x38 */
    CHECK(fp8_e4m3_encode(1.1875f) == 0x3A);   /* tie 1.125(0x39) vs 1.25(even,0x3A) -> 0x3A */
    CHECK_NEAR(fp8_e4m3_decode(fp8_e4m3_encode(1.1f)), 1.125, 0.0); /* 1.1 -> 1.125 (0x39) */

    /* subnormal ties: 1.5*2^-9 is midway between code 1 and code 2 -> even code 2 */
    CHECK(fp8_e4m3_encode(ldexpf(1.5f, -9)) == 0x02);
    /* gradual underflow: 2^-10 rounds to 0 (ties-to-even on code 0) */
    CHECK(fp8_e4m3_encode(ldexpf(1.0f, -10)) == 0x00);
}

static void test_e5m2(void) {
    CHECK_NEAR(fp8_e5m2_decode(0x3C), 1.0, 0.0);           /* 0_01111_00 */
    CHECK_NEAR(fp8_e5m2_decode(0x7B), 57344.0, 0.0);       /* (1+3/4)*2^15 */
    CHECK_NEAR(fp8_e5m2_decode(0x01), ldexp(1.0, -16), 0.0); /* min subnormal 1*2^-16 */
    CHECK_NEAR(fp8_e5m2_decode(0x04), ldexp(1.0, -14), 0.0); /* min normal 1.0*2^(1-15) */
    CHECK_NEAR(fp8_e5m2_decode(0x03), 3.0 * ldexp(1.0, -16), 0.0); /* max subnormal */
    CHECK(isinf(fp8_e5m2_decode(0x7C)) && fp8_e5m2_decode(0x7C) > 0);
    CHECK(isinf(fp8_e5m2_decode(0xFC)) && fp8_e5m2_decode(0xFC) < 0);
    CHECK(isnan(fp8_e5m2_decode(0x7D)));
    CHECK(isnan(fp8_e5m2_decode(0x7F)));
    CHECK(fp8_e5m2_encode(INFINITY) == 0x7C);
    CHECK(fp8_e5m2_encode(-INFINITY) == 0xFC);
    CHECK(fp8_e5m2_encode(1e9f) == 0x7C);                 /* overflow -> +inf, not 57344 */
    CHECK(fp8_e5m2_encode(57344.0f) == 0x7B);             /* exact max stays finite */
    CHECK(fp8_e5m2_encode(NAN) == 0x7F);

    int bad = 0;
    for (int c = 0; c <= 0x7B; c++) {
        float v = fp8_e5m2_decode((uint8_t)c);
        if (fp8_e5m2_encode(v) != (uint8_t)c) bad++;
    }
    CHECK(bad == 0);
}

static void test_e2m1(void) {
    const float expect[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int c = 0; c < 8; c++) {
        CHECK_NEAR(e2m1_decode((uint8_t)c), expect[c], 0.0);
        CHECK_NEAR(e2m1_decode((uint8_t)(c | 8)), -expect[c], 0.0);
        CHECK(e2m1_encode(expect[c]) == (uint8_t)c);
        CHECK(e2m1_encode(-expect[c]) == (uint8_t)(c | 8));
    }
    /* round-to-nearest-even ties (code parity = mantissa LSB) */
    CHECK(e2m1_encode(0.25f) == 0);   /* tie 0.0(0,even) vs 0.5(1) */
    CHECK(e2m1_encode(0.75f) == 2);   /* tie 0.5(1) vs 1.0(2,even) */
    CHECK(e2m1_encode(1.25f) == 2);   /* tie 1.0(2) vs 1.5(3) */
    CHECK(e2m1_encode(1.75f) == 4);   /* tie 1.5(3) vs 2.0(4) */
    CHECK(e2m1_encode(2.5f) == 4);    /* tie 2.0(4) vs 3.0(5) */
    CHECK(e2m1_encode(3.5f) == 6);    /* tie 3.0(5) vs 4.0(6) */
    CHECK(e2m1_encode(5.0f) == 6);    /* tie 4.0(6) vs 6.0(7) -> 4.0 */
    /* saturation at +-6 */
    CHECK(e2m1_encode(100.0f) == 7);
    CHECK(e2m1_encode(-100.0f) == (8 | 7));
    /* sign bit is preserved on negative small values */
    CHECK(e2m1_encode(-0.75f) == (8 | 2));
    CHECK(e2m1_encode(-0.1f) == 8);
}

static void test_e8m0(void) {
    CHECK_NEAR(e8m0_decode(127), 1.0, 0.0);
    CHECK_NEAR(e8m0_decode(128), 2.0, 0.0);
    CHECK_NEAR(e8m0_decode(126), 0.5, 0.0);
    CHECK_NEAR(e8m0_decode(0), ldexp(1.0, -127), 0.0);
    CHECK_NEAR(e8m0_decode(254), ldexp(1.0, 127), 0.0);
    CHECK(isnan(e8m0_decode(255)));
    CHECK(e8m0_encode_pow2(1.0f) == 127);
    CHECK(e8m0_encode_pow2(2.0f) == 128);
    CHECK(e8m0_encode_pow2(0.25f) == 125);
    CHECK(e8m0_encode_pow2(3.0f) == 129);      /* nearest power of two to 3 is 4 */
    CHECK(e8m0_encode_pow2(0.0f) == 0);
    CHECK(e8m0_encode_pow2(-1.0f) == 0);
    CHECK(e8m0_encode_pow2(INFINITY) == 254);
    CHECK(e8m0_encode_pow2(NAN) == 255);
    for (int e = 0; e <= 254; e++) {
        float v = e8m0_decode((uint8_t)e);
        CHECK(e8m0_encode_pow2(v) == (uint8_t)e); /* exact powers of two round-trip */
    }
}

static void test_mxfp4_block_layout(void) {
    /* n = 7, amax = 6 -> scale = 2^ceil(log2(6/6)) = 1.0 (e8m0 code 127) */
    float x[7] = {4.0f, 0.5f, -1.0f, 3.0f, 0.0f, -6.0f, 1.5f};
    uint8_t packed[4] = {0xAA, 0xAA, 0xAA, 0xAA};
    uint8_t scale = 0;
    mxfp4_quant_block(x, 7, packed, &scale);
    CHECK(scale == 127);
    /* nibble order: low nibble = even index, high nibble = odd index
     * codes: 4.0->6, 0.5->1, -1.0->0xA, 3.0->5, 0.0->0, -6.0->0xF, 1.5->3 */
    CHECK(packed[0] == (uint8_t)((1 << 4) | 6));   /* 0x16 */
    CHECK(packed[1] == (uint8_t)((5 << 4) | 0xA)); /* 0x5A */
    CHECK(packed[2] == (uint8_t)((0xF << 4) | 0)); /* 0xF0 */
    CHECK(packed[3] == 0x03);
    float out[7] = {0};
    mxfp4_dequant_block(packed, 7, scale, out);
    for (int i = 0; i < 7; i++) CHECK_NEAR(out[i], x[i], 0.0);
}

static void test_mxfp4_error_bounds(void) {
    /* deterministic pseudo-random block spanning +-5.5, n = 32 */
    float x[MXFP4_BLOCK];
    uint32_t s = 12345u;
    for (int i = 0; i < MXFP4_BLOCK; i++) {
        s = s * 1664525u + 1013904223u;
        float u = (float)((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f; /* [-1, 1) */
        x[i] = u * 5.5f;
    }
    uint8_t packed[MXFP4_BLOCK / 2];
    uint8_t scale = 0;
    mxfp4_quant_block(x, MXFP4_BLOCK, packed, &scale);
    float sc = e8m0_decode(scale);

    /* scale is a power of two and no element saturates: max|x| <= 6 * scale */
    int exp2 = 0;
    float mant = frexpf(sc, &exp2);
    CHECK_NEAR(mant, 0.5, 1e-6);
    float amax = 0.0f;
    for (int i = 0; i < MXFP4_BLOCK; i++)
        if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
    CHECK(amax <= 6.0f * sc + 1e-6f);
    CHECK(amax > 3.0f * sc - 1e-6f); /* smallest such power of two */

    float out[MXFP4_BLOCK];
    mxfp4_dequant_block(packed, MXFP4_BLOCK, scale, out);
    double worst_rel = 0.0, worst_abs_small = 0.0;
    for (int i = 0; i < MXFP4_BLOCK; i++) {
        float ax = fabsf(x[i]);
        if (ax >= sc) {
            double rel = (double)fabsf(out[i] - x[i]) / (double)ax;
            if (rel > worst_rel) worst_rel = rel;
        } else {
            double ae = (double)fabsf(out[i] - x[i]);
            if (ae > worst_abs_small) worst_abs_small = ae;
        }
        /* dequantised values live on the grid 0.5*scale and never exceed 6*scale */
        CHECK(fabsf(out[i]) <= 6.0f * sc + 1e-6f);
        CHECK_NEAR(out[i] / sc * 2.0, roundf(out[i] / sc * 2.0), 1e-4);
    }
    /* E2M1 has ~1 bit of mantissa: worst relative error in [scale, 6*scale] is 20% */
    CHECK(worst_rel <= 0.205);
    CHECK(worst_abs_small <= 0.26 * (double)sc);
    printf("  [mxfp4] scale=%.6g (e8m0=%u) worst_rel=%.4f worst_abs_below_scale=%.4f*scale\n",
           (double)sc, (unsigned)scale, worst_rel, worst_abs_small / (double)sc);
}

static void test_mxfp4_zero_block(void) {
    float x[MXFP4_BLOCK] = {0};
    uint8_t packed[MXFP4_BLOCK / 2];
    uint8_t scale = 0;
    memset(packed, 0xEE, sizeof(packed));
    mxfp4_quant_block(x, MXFP4_BLOCK, packed, &scale); /* must also clear packed bytes */
    CHECK(scale == 127);
    int any = 0;
    for (int i = 0; i < MXFP4_BLOCK / 2; i++) any |= packed[i];
    CHECK(any == 0);
    float out[MXFP4_BLOCK];
    mxfp4_dequant_block(packed, MXFP4_BLOCK, scale, out);
    for (int i = 0; i < MXFP4_BLOCK; i++) CHECK(out[i] == 0.0f);
}

int main(void) {
    test_e4m3_table();
    test_e4m3_roundtrip_and_rounding();
    test_e5m2();
    test_e2m1();
    test_e8m0();
    test_mxfp4_block_layout();
    test_mxfp4_error_bounds();
    test_mxfp4_zero_block();
    if (g_fail) {
        fprintf(stderr, "test_fp8mx: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("test_fp8mx: all checks passed\n");
    return 0;
}
