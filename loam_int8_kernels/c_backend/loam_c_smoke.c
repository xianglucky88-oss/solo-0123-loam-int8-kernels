/*
 * loam_c_smoke.c - tiny host-side ABI/kernel smoke test.
 *
 * Compiled by `make test` in this directory; includes the kernel source so
 * no extra link flags are needed.  Exits non-zero on any mismatch.
 */
#include "loam_c.c"

#include <stdio.h>
#include <string.h>

static int failures = 0;

static void check_int(const char *what, long long got, long long want) {
    if (got != want) {
        printf("FAIL %s: got %lld want %lld\n", what, got, want);
        failures++;
    } else {
        printf("ok   %s = %lld\n", what, got);
    }
}

static void check_double(const char *what, double got, double want) {
    double tol = 1e-12;
    if (got - want > tol || want - got > tol) {
        printf("FAIL %s: got %.17g want %.17g\n", what, got, want);
        failures++;
    } else {
        printf("ok   %s = %.17g\n", what, got);
    }
}

int main(void) {
    printf("version: %s\n", loam_version());

    /* M=1 K=3 N=2, zero zero-points:
     * A = [1,-2,3]; W column0=[1,1,1] -> dot 2;
     *                 column1=[2,-1,0] -> dot 4. */
    int8_t A[3] = {1, -2, 3};
    int8_t Wcol[6] = {1, 1, 1, 2, -1, 0};
    int32_t wz[2] = {0, 0};
    int32_t acc[2] = {0, 0};
    int br = -1, bc = -1;
    int rc = loam_matmul_int(1, 3, 2, A, Wcol, wz, 0, acc, &br, &bc);
    check_int("matmul rc", rc, LOAM_OK);
    check_int("acc[0]", acc[0], 2);
    check_int("acc[1]", acc[1], 4);

    double ws[2] = {0.25, 0.5};
    double bias[2] = {0.1, -0.2};
    double out[2] = {0.0, 0.0};
    rc = loam_layer_forward(1, 3, 2, A, Wcol, ws, wz, bias,
                          0.5, 0, LOAM_ACT_IDENTITY, out, acc, &br, &bc);
    check_int("forward rc", rc, LOAM_OK);
    check_double("out[0] = 2*(0.5*0.25)+0.1", out[0], 0.35);
    check_double("out[1] = 4*(0.5*0.5)-0.2", out[1], 0.8);
    check_int("acc reused [0]", acc[0], 2);
    check_int("acc reused [1]", acc[1], 4);

    /* ReLU with a negative bias on column 0 must clamp to exactly 0. */
    double bias_relu[2] = {-1.0, 0.0};
    rc = loam_layer_forward(1, 3, 2, A, Wcol, ws, wz, bias_relu,
                            0.5, 0, LOAM_ACT_RELU, out, NULL, &br, &bc);
    check_int("relu rc", rc, LOAM_OK);
    check_double("relu out[0] clamps", out[0], 0.0);
    check_double("relu out[1]", out[1], 1.0);

    /* Nonzero twin zero-points, K=5 tail length, mirrors conformance data:
     * left zero -14, right zero 10.  Just assert the corrected value equals
     * the hand-derived centered dot for the first cell. */
    int8_t a2[5] = {1, 0, -2, 3, 0};
    int8_t w2col[5] = {2, 0, -1, 1, 1}; /* b column 0 values */
    int32_t wz2[1] = {10};
    int32_t acc2[1] = {0};
    rc = loam_matmul_int(1, 5, 1, a2, w2col, wz2, -14, acc2, &br, &bc);
    /* raw = 1*2 + 0*0 + (-2)*(-1) + 3*1 + 0*1 = 7
     * row_sum(A) = 2; col_sum(W) = 3; K=5; az=-14; wz=10
     * centered = 7 - 10*2 - (-14)*3 + 5*(-14)*10
     *          = 7 - 20 + 42 - 700 = -671 */
    check_int("nonzero-zero rc", rc, LOAM_OK);
    check_int("nonzero-zero centered", acc2[0], -671);

    /* Overflow: K=33026, all 127 with both zeros -128 -> 33026*255^2. */
    enum { BIG_K = 33026 };
    int8_t *big_a = (int8_t *)malloc((size_t)BIG_K);
    int8_t *big_w = (int8_t *)malloc((size_t)BIG_K);
    if (big_a == NULL || big_w == NULL) {
        printf("FAIL: out of memory for smoke overflow case\n");
        return 2;
    }
    memset(big_a, 127, (size_t)BIG_K);
    memset(big_w, 127, (size_t)BIG_K);
    int32_t wz_big[1] = {-128};
    int32_t acc_big[1] = {0};
    rc = loam_matmul_int(1, BIG_K, 1, big_a, big_w, wz_big, -128,
                         acc_big, &br, &bc);
    check_int("overflow rc == LOAM_ERR_OVERFLOW", rc, LOAM_ERR_OVERFLOW);
    check_int("overflow row coord", br, 0);
    check_int("overflow col coord", bc, 0);
    free(big_a);
    free(big_w);

    if (failures == 0) {
        printf("LOAM C SMOKE: ALL OK\n");
        return 0;
    }
    printf("LOAM C SMOKE: %d FAILURE(S)\n", failures);
    return 1;
}
