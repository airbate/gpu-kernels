import numpy as np

BLOCK = 1024


def dropout(x, p, seed):
    """Tiled inverted dropout: same keep test and scale as triton/08-dropout.py.

    Triton draws the mask with tl.rand(seed, offsets); NumPy has no matching
    generator, so this check uses a seeded NumPy generator for the mask."""
    flat = x.reshape(-1)
    rng = np.random.default_rng(seed)
    r = rng.random(flat.size, dtype=np.float32)
    out = np.empty_like(flat)
    for start in range(0, flat.size, BLOCK):
        stop = min(start + BLOCK, flat.size)
        keep = r[start:stop] > p
        out[start:stop] = np.where(keep, flat[start:stop] * (1.0 / (1.0 - p)), 0.0)
    return out.reshape(x.shape)


np.random.seed(15)
x = (np.random.randn(3, 1000) * 2).astype(np.float32)
p = 0.3
seed = 123

out = dropout(x, p, seed)
rng = np.random.default_rng(seed)
mask = rng.random(x.size, dtype=np.float32) > p
ref = np.where(mask, x.reshape(-1) / (1.0 - p), 0.0).reshape(x.shape)
err = np.max(np.abs(out - ref))
keep_rate = float(mask.mean())
assert err < 1e-6
assert abs(keep_rate - (1.0 - p)) < 0.01
assert np.array_equal(out.reshape(-1) == 0, ~mask)
print(f"PASS dropout max_err={err:.3e} keep_rate={keep_rate:.4f}")
