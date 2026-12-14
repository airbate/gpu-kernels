import numpy as np

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32


def int8_matmul(a, b, a_scale, b_scale):
    """Tiled int8 GEMM with per-row A and per-col B scales, like triton/10-int8-matmul.py."""
    m, k = a.shape
    n = b.shape[1]
    out = np.empty((m, n), dtype=np.float16)
    for m0 in range(0, m, BLOCK_M):
        for n0 in range(0, n, BLOCK_N):
            acc = np.zeros(
                (min(BLOCK_M, m - m0), min(BLOCK_N, n - n0)), dtype=np.int32
            )
            for k0 in range(0, k, BLOCK_K):
                a_blk = a[m0:m0 + BLOCK_M, k0:k0 + BLOCK_K].astype(np.int32)
                b_blk = b[k0:k0 + BLOCK_K, n0:n0 + BLOCK_N].astype(np.int32)
                acc += a_blk @ b_blk
            deq = acc.astype(np.float32) * a_scale[m0:m0 + BLOCK_M, None] * b_scale[None, n0:n0 + BLOCK_N]
            out[m0:m0 + BLOCK_M, n0:n0 + BLOCK_N] = deq.astype(np.float16)
    return out


np.random.seed(16)
m, k, n = 70, 100, 50
a = np.random.randint(-128, 128, size=(m, k), dtype=np.int8)
b = np.random.randint(-128, 128, size=(k, n), dtype=np.int8)
a_scale = (np.random.uniform(0.5, 1.5, size=m) / 127.0).astype(np.float32)
b_scale = (np.random.uniform(0.5, 1.5, size=n) / 127.0).astype(np.float32)

out = int8_matmul(a, b, a_scale, b_scale)
ref = (a.astype(np.float64) @ b.astype(np.float64)) * a_scale[:, None] * b_scale[None, :]
err = np.max(np.abs(out.astype(np.float32) - ref))
assert np.allclose(out, ref, rtol=1e-3, atol=1e-3)  # float16 rounding only
print(f"PASS int8-matmul max_err={err:.3e}")
