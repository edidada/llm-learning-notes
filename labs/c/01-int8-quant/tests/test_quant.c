#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "quant.h"

static int failures = 0;

#define CHECK(cond, ...)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            failures++;                                         \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);         \
            printf(__VA_ARGS__);                                \
            printf("\n");                                       \
        }                                                       \
    } while (0)

static void test_int8_roundtrip(void) {
    float x[8] = {0.1f, -0.25f, 0.5f, -0.75f, 1.0f, -1.25f, 0.3f, -0.05f};
    int8_t q[8];
    float scale = 0.0f;
    float y[8];
    quantize_group_int8(x, q, &scale, 8);
    dequantize_group_int8(q, scale, y, 8);

    CHECK(scale > 0.0f, "scale should be > 0");
    for (int i = 0; i < 8; i++) {
        CHECK(fabsf(y[i] - x[i]) <= scale * 0.5f + 1e-6f,
              "int8 err too large at %d: %.6f vs %.6f", i, (double)y[i], (double)x[i]);
        CHECK(q[i] >= -127 && q[i] <= 127, "int8 out of range at %d: %d", i, (int)q[i]);
    }
}

static void test_int8_zero_vector(void) {
    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int8_t q[4];
    float scale = -1.0f;
    float y[4];
    quantize_group_int8(x, q, &scale, 4);
    dequantize_group_int8(q, scale, y, 4);
    for (int i = 0; i < 4; i++) {
        CHECK(y[i] == 0.0f, "zero vector should dequantize to zero");
        CHECK(q[i] == 0, "zero vector should quantize to zero");
    }
}

static void test_int4_roundtrip(void) {
    float x[8] = {0.1f, -0.25f, 0.5f, -0.75f, 1.0f, -1.25f, 0.3f, -0.05f};
    uint8_t packed[4];
    float scale = 0.0f;
    float y[8];
    quantize_group_int4(x, packed, &scale, 8);
    dequantize_group_int4(packed, scale, y, 8);

    CHECK(scale > 0.0f, "int4 scale should be > 0");
    for (int i = 0; i < 8; i++) {
        CHECK(fabsf(y[i] - x[i]) <= scale * 0.5f + 1e-6f,
              "int4 err too large at %d: %.6f vs %.6f", i, (double)y[i], (double)x[i]);
    }
}

static void test_int4_odd_length(void) {
    float x[3] = {0.5f, -0.5f, 0.25f};
    uint8_t packed[2];
    float scale = 0.0f;
    float y[3];
    quantize_group_int4(x, packed, &scale, 3);
    dequantize_group_int4(packed, scale, y, 3);
    for (int i = 0; i < 3; i++) {
        CHECK(fabsf(y[i] - x[i]) <= scale * 0.5f + 1e-6f, "int4 odd length err at %d", i);
    }
}

static void test_dot_int8(void) {
    int8_t a[4] = {1, 2, 3, 4};
    int8_t b[4] = {1, 1, 1, 1};
    CHECK(dot_int8(a, b, 4) == 10, "dot_int8 basic failed: %d", (int)dot_int8(a, b, 4));

    int8_t c[3] = {-127, 127, 127};
    int8_t d[3] = {-127, 127, 127};
    int32_t expected = 127 * 127 * 3;
    CHECK(dot_int8(c, d, 3) == expected, "dot_int8 large failed: %d", (int)dot_int8(c, d, 3));
}

static void test_matvec_int8(void) {
    enum { ROWS = 2, COLS = 8, GROUP = 4 };
    const int groups = COLS / GROUP;

    float w[ROWS][COLS];
    float x[COLS];
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            w[r][c] = sinf(0.7f * (float)(r * COLS + c + 1));
        }
    }
    for (int c = 0; c < COLS; c++) {
        x[c] = cosf(0.3f * (float)(c + 1));
    }

    int8_t wq[ROWS][COLS];
    /* Flat [ROWS * groups] layout, matching matvec_int8's w_scales[r * groups + g]. */
    float w_scales[ROWS * 2];
    int8_t xq[COLS];
    float x_scales[GROUP];

    for (int r = 0; r < ROWS; r++) {
        for (int g = 0; g < groups; g++) {
            quantize_group_int8(&w[r][g * GROUP], &wq[r][g * GROUP], &w_scales[r * groups + g], GROUP);
        }
    }
    for (int g = 0; g < groups; g++) {
        quantize_group_int8(&x[g * GROUP], &xq[g * GROUP], &x_scales[g], GROUP);
    }

    float y[ROWS];
    matvec_int8(&wq[0][0], w_scales, xq, x_scales, y, ROWS, COLS, GROUP);

    for (int r = 0; r < ROWS; r++) {
        float ref = 0.0f;
        for (int c = 0; c < COLS; c++) ref += w[r][c] * x[c];
        float tol = 0.05f + 0.02f * fabsf(ref);
        CHECK(fabsf(y[r] - ref) <= tol, "matvec_int8 row %d: got %.6f ref %.6f", r, (double)y[r], (double)ref);
    }
}

int main(void) {
    test_int8_roundtrip();
    test_int8_zero_vector();
    test_int4_roundtrip();
    test_int4_odd_length();
    test_dot_int8();
    test_matvec_int8();

    if (failures == 0) {
        printf("test_quant: all tests passed\n");
        return 0;
    }
    printf("test_quant: %d failure(s)\n", failures);
    return 1;
}
