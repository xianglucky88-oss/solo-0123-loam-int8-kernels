/*
 * loam_c.h - C backend for the loam_int8_kernels INT8 MLP.
 *
 * Stable C ABI consumed by loam_int8_kernels/cbackend.py through ctypes.
 * The kernels are single-threaded and use only the C standard library.
 *
 * Integer semantics mirror loam_int8_kernels/matmul_int.py exactly:
 *   raw      = sum_k A[i,k] * W[j,k]          (W is column-packed)
 *   centered = raw - w_zero[j] * row_sum[i]
 *                - a_zero * col_sum[j]
 *                + K * a_zero * w_zero[j]
 *   acc      = checked_int32(centered)       (OverflowError on violation)
 *
 * The rescale/bias/activation stage mirrors rescale.py + bias.py +
 * activations.py with the same double-precision operation order.
 */
#ifndef LOAM_C_BACKEND_H
#define LOAM_C_BACKEND_H

#include <stdint.h>

#define LOAM_OK 0
#define LOAM_ERR_ARGUMENT 1
#define LOAM_ERR_OVERFLOW 2
#define LOAM_ERR_NOMEM 3
#define LOAM_ERR_BADACTIVATION 4

#define LOAM_ACT_IDENTITY 0
#define LOAM_ACT_RELU 1

#ifdef __cplusplus
extern "C" {
#endif

const char *loam_version(void);

/*
 * Integer matrix multiplication with affine zero-point correction and
 * explicit INT32 accumulation bounds.
 *
 *   A       : M*K int8, row-major activations  (A[i*K + k])
 *   Wcol    : N*K int8, column-packed weights (Wcol[j*K + k])
 *   w_zero  : N int32 per-output-column weight zero points
 *   a_zero  : activation (left matrix) shared zero point
 *   acc     : M*N int32 output, receives the centered checked values
 *   bad_row/bad_col (optional): first out-of-range cell coordinates
 *
 * Returns LOAM_OK or LOAM_ERR_OVERFLOW. On overflow the caller must discard
 * the accumulator buffer; the call never delivers a partial result through
 * the Python entry.
 */
int loam_matmul_int(int M, int K, int N,
                    const int8_t *A,
                    const int8_t *Wcol,
                    const int32_t *w_zero,
                    int32_t a_zero,
                    int32_t *acc,
                    int *bad_row, int *bad_col);

/*
 * Fused single dense layer: integer matmul + zero-point correction +
 * INT32 bounds check + per-column rescale + bias + activation.
 *
 *   w_scale : N doubles, per-output-column symmetric/affine weight scales
 *   act_scale: activation scale (single shared affine parameter)
 *   bias    : N doubles, output-column biases
 *   act_kind: LOAM_ACT_IDENTITY or LOAM_ACT_RELU
 *   out     : M*N doubles, final layer output
 *   acc     : optional M*N int32 buffer receiving centered accumulators
 *             (pass NULL to skip)
 */
int loam_layer_forward(int M, int K, int N,
                       const int8_t *A,
                       const int8_t *Wcol,
                       const double *w_scale,
                       const int32_t *w_zero,
                       const double *bias,
                       double act_scale,
                       int32_t a_zero,
                       int act_kind,
                       double *out,
                       int32_t *acc,
                       int *bad_row, int *bad_col);

#ifdef __cplusplus
}
#endif

#endif /* LOAM_C_BACKEND_H */
