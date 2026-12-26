import numpy as np
from numba import njit, prange
@njit(parallel=True, cache=True)
def softmax_splat(img, shift, near, beta):
    """Bilinear softmax splatting with importance exp(beta*near), near in px of disparity."""
    H, W, C = img.shape; out = np.zeros((H, W, C), np.float32); hit = np.zeros((H, W), np.uint8)
    for y in prange(H):
        ws = np.zeros(W); a = np.zeros((W, C)); m = near[y].max()
        for i in range(W):
            x = i + shift[y, i]; x0 = int(np.floor(x)); f = x - x0; e = np.exp(max(beta * (near[y, i] - m), -60.0))
            for k in range(2):
                X = x0 + k; w = f if k else 1 - f
                if 0 <= X < W and w > 1e-3:
                    ws[X] += w * e; hit[y, X] = 1
                    for c in range(C): a[X, c] += w * e * img[y, i, c]
        for X in range(W):
            if hit[y, X]:
                for c in range(C): out[y, X, c] = a[X, c] / ws[X]
    return out, hit
