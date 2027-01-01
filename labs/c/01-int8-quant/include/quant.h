#ifndef LLM_QUANT_H
#define LLM_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Symmetric per-group INT8 quantization.
 * For each group of `n` floats:
 *   amax  = max |x_i|
 *   scale = amax / 127
 *   q_i   = clamp(round(x_i / scale), -127, 127)
 */
void quantize_group_int8(const float *x, int8_t *q, float *scale, int n);
void dequantize_group_int8(const int8_t *q, float scale, float *x, int n);

/* INT8 x INT8 dot product with int32 accumulation. */
int32_t dot_int8(const int8_t *a, const int8_t *b, int n);

/*
 * Quantized matrix-vector product: y[r] = sum_g scale_w[r,g] * scale_x[g] *
 * dot(w_q[r, g], x_q[g]).  `group_size` divides cols (last group may be short).
 * w_q layout: [rows, cols]; w_scales layout: [rows, groups]; x_scales: [groups].
 */
void matvec_int8(const int8_t *w_q, const float *w_scales,
                 const int8_t *x_q, const float *x_scales,
                 float *y, int rows, int cols, int group_size);

/*
 * Symmetric per-group INT4 quantization (range [-7, 7]).
 * Two signed 4-bit values are packed per byte: low nibble = even index,
 * high nibble = odd index.
 */
void quantize_group_int4(const float *x, uint8_t *packed, float *scale, int n);
void dequantize_group_int4(const uint8_t *packed, float scale, float *x, int n);

#ifdef __cplusplus
}
#endif

#endif /* LLM_QUANT_H */
