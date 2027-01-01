#include "quant.h"

#include <math.h>
#include <string.h>

static float group_amax(const float *x, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    return amax;
}

void quantize_group_int8(const float *x, int8_t *q, float *scale, int n) {
    float amax = group_amax(x, n);
    float s = amax > 0.0f ? amax / 127.0f : 1.0f;
    *scale = s;
    for (int i = 0; i < n; i++) {
        float v = x[i] / s;
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        q[i] = (int8_t)lrintf(v);
    }
}

void dequantize_group_int8(const int8_t *q, float scale, float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = (float)q[i] * scale;
    }
}

int32_t dot_int8(const int8_t *a, const int8_t *b, int n) {
    int32_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

void matvec_int8(const int8_t *w_q, const float *w_scales,
                 const int8_t *x_q, const float *x_scales,
                 float *y, int rows, int cols, int group_size) {
    int groups = (cols + group_size - 1) / group_size;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int g = 0; g < groups; g++) {
            int start = g * group_size;
            int len = cols - start < group_size ? cols - start : group_size;
            int32_t ip = dot_int8(w_q + (size_t)r * (size_t)cols + (size_t)start, x_q + start, len);
            acc += (float)ip * w_scales[(size_t)r * (size_t)groups + (size_t)g] * x_scales[g];
        }
        y[r] = acc;
    }
}

void quantize_group_int4(const float *x, uint8_t *packed, float *scale, int n) {
    float amax = group_amax(x, n);
    float s = amax > 0.0f ? amax / 7.0f : 1.0f;
    *scale = s;
    int bytes = (n + 1) / 2;
    memset(packed, 0, (size_t)bytes);
    for (int i = 0; i < n; i++) {
        float v = x[i] / s;
        if (v > 7.0f) v = 7.0f;
        if (v < -7.0f) v = -7.0f;
        long q = lrintf(v);
        uint8_t nib = (uint8_t)((long)q & 0x0F);
        if ((i & 1) == 0) {
            packed[i / 2] |= nib;
        } else {
            packed[i / 2] |= (uint8_t)(nib << 4);
        }
    }
}

void dequantize_group_int4(const uint8_t *packed, float scale, float *x, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t byte = packed[i / 2];
        uint8_t nib = (i & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0F);
        int v = (nib & 0x08) ? (int)nib - 16 : (int)nib;
        x[i] = (float)v * scale;
    }
}
