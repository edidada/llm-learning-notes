#include "fp8mx.h"

#include <math.h>
#include <string.h>

/* ===================== FP8 E4M3FN ===================== */

float fp8_e4m3_decode(uint8_t code) {
    int sign = (code >> 7) & 1;
    int e = (code >> 3) & 0x0F;
    int m = code & 0x07;
    float v;
    if (e == 0x0F && m == 0x07) {
        return NAN; /* the only NaN encoding in E4M3FN (0x7F / 0xFF) */
    }
    if (e == 0) {
        v = ldexpf((float)m, -9); /* subnormal: m * 2^-9 */
    } else {
        v = ldexpf(1.0f + (float)m / 8.0f, e - 7);
    }
    return sign ? -v : v;
}

uint8_t fp8_e4m3_encode(float x) {
    if (isnan(x)) return 0x7F;
    uint8_t sign = signbit(x) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7E); /* saturate to max finite */

    /* Nearest representable magnitude; ties -> even code (round-to-nearest-even).
     * 127 candidates: fine for a learning lab, production code uses bit tricks. */
    uint8_t best = 0;
    float best_d = fabsf(ax - 0.0f);
    for (uint8_t c = 1; c <= 0x7E; c++) {
        float v = fabsf(fp8_e4m3_decode(c));
        float d = fabsf(ax - v);
        if (d < best_d || (d == best_d && ((c & 1u) == 0u) && ((best & 1u) != 0u))) {
            best = c;
            best_d = d;
        }
    }
    return (uint8_t)(sign | best);
}

/* ===================== FP8 E5M2 ===================== */

float fp8_e5m2_decode(uint8_t code) {
    int sign = (code >> 7) & 1;
    int e = (code >> 2) & 0x1F;
    int m = code & 0x03;
    float v;
    if (e == 0x1F) {
        if (m == 0) {
            v = INFINITY;
            return sign ? -v : v;
        }
        return NAN;
    }
    if (e == 0) {
        v = ldexpf((float)m, -16); /* subnormal: m * 2^-16 */
    } else {
        v = ldexpf(1.0f + (float)m / 4.0f, e - 15);
    }
    return sign ? -v : v;
}

uint8_t fp8_e5m2_encode(float x) {
    if (isnan(x)) return 0x7F;
    uint8_t sign = signbit(x) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (isinf(ax) || ax > 57344.0f) return (uint8_t)(sign | 0x7C); /* +-inf */
    if (ax == 57344.0f) return (uint8_t)(sign | 0x7B);            /* max finite, not inf */

    uint8_t best = 0;
    float best_d = ax;
    for (uint8_t c = 1; c <= 0x7B; c++) {
        float v = fabsf(fp8_e5m2_decode(c));
        float d = fabsf(ax - v);
        if (d < best_d || (d == best_d && ((c & 1u) == 0u) && ((best & 1u) != 0u))) {
            best = c;
            best_d = d;
        }
    }
    return (uint8_t)(sign | best);
}

/* ===================== FP4 E2M1 ===================== */

static const float E2M1_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

float e2m1_decode(uint8_t code) {
    float v = E2M1_MAG[code & 0x07u];
    return (code & 0x08u) ? -v : v;
}

uint8_t e2m1_encode(float x) {
    uint8_t sign = signbit(x) ? 0x08u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 6.0f) return (uint8_t)(sign | 0x07u);

    uint8_t best = 0;
    float best_d = ax; /* distance to 0.0 */
    for (uint8_t c = 1; c < 8; c++) {
        float d = fabsf(ax - E2M1_MAG[c]);
        if (d < best_d || (d == best_d && ((c & 1u) == 0u) && ((best & 1u) != 0u))) {
            best = c;
            best_d = d;
        }
    }
    return (uint8_t)(sign | best);
}

/* ===================== E8M0 scale ===================== */

float e8m0_decode(uint8_t e) {
    if (e == 255u) return NAN;
    return ldexpf(1.0f, (int)e - 127);
}

uint8_t e8m0_encode_pow2(float x) {
    if (isnan(x)) return 255;  /* NaN */
    if (!(x > 0.0f)) return 0; /* underflow / non-positive -> 2^-127 */
    if (isinf(x)) return 254;  /* saturate to 2^127 */
    long e = lround((double)log2((double)x)) + 127;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return (uint8_t)e;
}

/* ===================== MXFP4 block ===================== */

void mxfp4_quant_block(const float *x, int n, uint8_t *packed, uint8_t *scale_out) {
    if (n > MXFP4_BLOCK) n = MXFP4_BLOCK;
    int nbytes = (n + 1) / 2;
    memset(packed, 0, (size_t)nbytes);

    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }

    uint8_t scale;
    if (amax > 0.0f) {
        /* smallest power of two s such that amax / s <= 6  =>  s = 2^ceil(log2(amax/6)) */
        double lg = log2((double)amax / 6.0);
        long e = (long)ceil(lg) + 127;
        if (e < 0) e = 0;
        if (e > 254) e = 254;
        scale = (uint8_t)e;
    } else {
        scale = 127; /* 2^0 = 1.0 for an all-zero block */
    }
    *scale_out = scale;

    float s = e8m0_decode(scale);
    for (int i = 0; i < n; i++) {
        uint8_t c = (uint8_t)(e2m1_encode(x[i] / s) & 0x0Fu);
        if ((i & 1) == 0) {
            packed[i / 2] |= c; /* low nibble = even index */
        } else {
            packed[i / 2] |= (uint8_t)(c << 4); /* high nibble = odd index */
        }
    }
}

void mxfp4_dequant_block(const uint8_t *packed, int n, uint8_t scale, float *out) {
    if (n > MXFP4_BLOCK) n = MXFP4_BLOCK;
    float s = e8m0_decode(scale);
    for (int i = 0; i < n; i++) {
        uint8_t byte = packed[i / 2];
        uint8_t nib = (i & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        out[i] = e2m1_decode(nib) * s;
    }
}
