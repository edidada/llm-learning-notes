#ifndef LLM_FP8MX_H
#define LLM_FP8MX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * 2025-2026 low-precision formats used by LLM training/serving hardware:
 *   - FP8 E4M3FN  (OCP FP8, NVIDIA H100/H200/Blackwell, DeepSeek-V3 training & inference)
 *   - FP8 E5M2    (OCP FP8, larger dynamic range, usually for gradients)
 *   - FP4 E2M1    (OCP MXFP4 / NVIDIA NVFP4 element format, Blackwell)
 *   - E8M0        (MX shared scale: pure power of two, value = 2^(e - 127))
 *   - MXFP4 block quantization: block of 32 elements share one E8M0 scale,
 *     4-bit E2M1 codes packed 2 per byte (low nibble = even index).
 */

#define MXFP4_BLOCK 32

/* ---- FP8 E4M3FN: 1 sign | 4 exp (bias 7) | 3 mantissa; no inf; NaN = 0x7F/0xFF; max 448 ---- */
uint8_t fp8_e4m3_encode(float x); /* round-to-nearest-even, saturating to +-448, NaN -> 0x7F */
float fp8_e4m3_decode(uint8_t code);

/* ---- FP8 E5M2: 1 sign | 5 exp (bias 15) | 2 mantissa; IEEE-like inf / NaN; max 57344 ---- */
uint8_t fp8_e5m2_encode(float x); /* round-to-nearest-even; overflow -> +-inf (0x7C/0xFC) */
float fp8_e5m2_decode(uint8_t code);

/* ---- FP4 E2M1: 1 sign | 2 exp (bias 1) | 1 mantissa; magnitudes {0,.5,1,1.5,2,3,4,6} ---- */
uint8_t e2m1_encode(float x); /* returns 4-bit code 0..15; saturates at +-6 */
float e2m1_decode(uint8_t code);

/* ---- E8M0 shared scale: value = 2^(e - 127), e = 255 means NaN ---- */
uint8_t e8m0_encode_pow2(float x); /* round(log2(x)) + 127, clamped to [0, 254] */
float e8m0_decode(uint8_t e);

/* ---- MXFP4 block quantization (n <= 32) ----
 * packed: ceil(n/2) bytes, low nibble = even index, high nibble = odd index.
 * The shared scale is the smallest power of two s with max|x| <= 6*s (no saturation).
 */
void mxfp4_quant_block(const float *x, int n, uint8_t *packed, uint8_t *scale_out);
void mxfp4_dequant_block(const uint8_t *packed, int n, uint8_t scale, float *out);

#ifdef __cplusplus
}
#endif

#endif /* LLM_FP8MX_H */
