import numpy as np

BLOCK_M = 64


def rope(x, cos, sin):
    """Tiled rotate-half RoPE, following triton/07-rope.py's x = [x1 | x2] layout.

    x: (B, H, N, D); cos, sin: (N, D // 2)."""
    b, h, n, d = x.shape
    half = d // 2
    x = x.reshape(b * h, n, d)
    out = np.empty_like(x)
    for bh in range(b * h):
        for m0 in range(0, n, BLOCK_M):
            m1 = min(m0 + BLOCK_M, n)
            x1 = x[bh, m0:m1, :half].astype(np.float32)
            x2 = x[bh, m0:m1, half:].astype(np.float32)
            c = cos[m0:m1]
            s = sin[m0:m1]
            out[bh, m0:m1, :half] = (x1 * c - x2 * s).astype(x.dtype)
            out[bh, m0:m1, half:] = (x2 * c + x1 * s).astype(x.dtype)
    return out.reshape(b, h, n, d)


np.random.seed(13)
b, h, n, d = 2, 2, 70, 32
x = np.random.randn(b, h, n, d).astype(np.float32)
theta = np.outer(np.arange(n, dtype=np.float32), 1.0 / 10000.0 ** (np.arange(0, d, 2) / d))
cos = np.cos(theta).astype(np.float32)
sin = np.sin(theta).astype(np.float32)

out = rope(x, cos, sin)
x1, x2 = x[..., : d // 2], x[..., d // 2:]
ref = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
err = np.max(np.abs(out - ref))
assert err < 1e-5

# The rotation preserves the norm of each (x1, x2) pair.
out_norm = np.sqrt(out[..., : d // 2] ** 2 + out[..., d // 2:] ** 2)
in_norm = np.sqrt(x1**2 + x2**2)
assert np.allclose(out_norm, in_norm, rtol=1e-5, atol=1e-5)
print(f"PASS rope max_err={err:.3e}")
