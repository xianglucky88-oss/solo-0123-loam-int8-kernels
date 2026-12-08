/*
 * loam_c.c - single-threaded C kernels for the loam INT8 MLP backend.
 *
 * The integer arithmetic is exact: every product and the offset correction
 * are evaluated in int64_t before the explicit INT32 bounds check that
 * mirrors loam_int8_kernels/overflow.py.  Float rescaling keeps the same
 * scalar double operation order as rescale.py / bias.py / activations.py.
 */
#include "loam_c.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

const char *loam_version(void) {
    return "loam-cbackend/1.0";
}

static int valid_dims(int M, int K, int N) {
    return M > 0 && K > 0 && N > 0;
}

/*
 * Core cell loop.  When out != NULL the fused rescale/bias/activation stage
 * is written there; acc may be NULL even when out is provided.
 */
static int core_forward(int M, int K, int N,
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
                        int *bad_row, int *bad_col) {
    if (!valid_dims(M, K, N) || A == NULL || Wcol == NULL || w_zero == NULL) {
        return LOAM_ERR_ARGUMENT;
    }
    if (out != NULL) {
        if (w_scale == NULL || bias == NULL || !isfinite(act_scale) || act_scale <= 0.0) {
            return LOAM_ERR_ARGUMENT;
        }
        for (int j = 0; j < N; ++j) {
            if (!isfinite(w_scale[j]) || w_scale[j] <= 0.0) {
                return LOAM_ERR_ARGUMENT;
            }
        }
        if (act_kind != LOAM_ACT_IDENTITY && act_kind != LOAM_ACT_RELU) {
            return LOAM_ERR_BADACTIVATION;
        }
    }
    if (a_zero < -128 || a_zero > 127) {
        return LOAM_ERR_ARGUMENT;
    }
    for (int j = 0; j < N; ++j) {
        if (w_zero[j] < -128 || w_zero[j] > 127) {
            return LOAM_ERR_ARGUMENT;
        }
    }

    /* Per-column sums of the packed weights: sum_k Wcol[j*K + k]. */
    int64_t *col_sum = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    if (col_sum == NULL) {
        return LOAM_ERR_NOMEM;
    }
    for (int j = 0; j < N; ++j) {
        const int8_t *w = Wcol + (size_t)j * (size_t)K;
        int64_t s = 0;
        for (int k = 0; k < K; ++k) {
            s += (int64_t)w[k];
        }
        col_sum[j] = s;
    }

    int rc = LOAM_OK;
    for (int i = 0; i < M; ++i) {
        const int8_t *a = A + (size_t)i * (size_t)K;

        int64_t row_sum = 0;
        for (int k = 0; k < K; ++k) {
            row_sum += (int64_t)a[k];
        }

        for (int j = 0; j < N; ++j) {
            const int8_t *w = Wcol + (size_t)j * (size_t)K;

            int64_t raw = 0;
            for (int k = 0; k < K; ++k) {
                raw += (int64_t)a[k] * (int64_t)w[k];
            }

            const int64_t wz = (int64_t)w_zero[j];
            const int64_t az = (int64_t)a_zero;
            /* Exact twin-zero centering, same expression as offsets.py. */
            int64_t centered = raw
                             - wz * row_sum
                             - az * col_sum[j]
                             + (int64_t)K * az * wz;

            if (centered < INT32_MIN || centered > INT32_MAX) {
                if (bad_row != NULL) *bad_row = i;
                if (bad_col != NULL) *bad_col = j;
                rc = LOAM_ERR_OVERFLOW;
                goto done;
            }

            const int32_t value = (int32_t)centered;
            const size_t idx = (size_t)i * (size_t)N + (size_t)j;
            if (acc != NULL) {
                acc[idx] = value;
            }

            if (out != NULL) {
                /* Match rescale.py: value * (activation.scale * w_scale[j]). */
                double column_scale = act_scale * w_scale[j];
                double y = (double)value * column_scale;
                /* Match bias.py: scaled + bias[j]. */
                y = y + bias[j];
                /* Match activations.py ReLU: max(0.0, y). */
                if (act_kind == LOAM_ACT_RELU && !(y > 0.0)) {
                    y = 0.0;
                }
                out[idx] = y;
            }
        }
    }

done:
    free(col_sum);
    return rc;
}

int loam_matmul_int(int M, int K, int N,
                    const int8_t *A,
                    const int8_t *Wcol,
                    const int32_t *w_zero,
                    int32_t a_zero,
                    int32_t *acc,
                    int *bad_row, int *bad_col) {
    if (acc == NULL) {
        return LOAM_ERR_ARGUMENT;
    }
    return core_forward(M, K, N, A, Wcol, NULL, w_zero, NULL,
                        0.0, a_zero, LOAM_ACT_IDENTITY,
                        NULL, acc, bad_row, bad_col);
}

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
                       int *bad_row, int *bad_col) {
    if (out == NULL) {
        return LOAM_ERR_ARGUMENT;
    }
    return core_forward(M, K, N, A, Wcol, w_scale, w_zero, bias,
                        act_scale, a_zero, act_kind,
                        out, acc, bad_row, bad_col);
}
