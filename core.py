"""Core of the revised SmartDepth3D: torn-segment scanline rendering, disocclusion budget,
flow-guided affine-consistent depth, boundary snapping and disocclusion memory."""
import cv2, numpy as np
from numba import njit, prange

# ---------------------------------------------------------------- rendering
@njit(parallel=True, cache=True, fastmath=True)
def render_torn(img, shift, near, tau):
    """Forward render img (H,W,C float32) with x' = x + shift(x). `near` = z-buffer key (larger is closer).
    Segment [x'_i, x'_{i+1}] is a surface if 0 < length <= tau, otherwise it is torn."""
    H, W, C = img.shape
    out = np.zeros((H, W, C), np.float32); z = np.full((H, W), -1e9, np.float32); hit = np.zeros((H, W), np.uint8)
    for y in prange(H):
        for i in range(W):
            a = i + shift[y, i]; da = near[y, i]
            # pixel footprint: nearest centre, lower priority than a surface at equal depth
            X = int(np.floor(a + 0.5))
            if 0 <= X < W and da - 1e-3 > z[y, X]:
                z[y, X] = da - 1e-3; hit[y, X] = 1
                for c in range(C): out[y, X, c] = img[y, i, c]
            if i + 1 < W:
                b = i + 1 + shift[y, i + 1]; g = b - a
                if g > 1e-6 and g <= tau:
                    db = near[y, i + 1]
                    for X in range(max(0, int(np.ceil(a))), min(W - 1, int(np.floor(b))) + 1):
                        t = (X - a) / g; d = da + t * (db - da)
                        if d > z[y, X]:
                            z[y, X] = d; hit[y, X] = 1
                            for c in range(C): out[y, X, c] = (1 - t) * img[y, i, c] + t * img[y, i + 1, c]
    return out, z, hit

# ---------------------------------------------------------------- disocclusion budget
def hole_bound(q, kappa, tau, sign=-1.0, strict=False):
    """Pre-render prediction of the hole fraction for shift = sign*kappa*q (q: H,W disparity shape)."""
    # same single-precision shifts as the renderer, summed in double precision
    sh = (sign * kappa * q).astype(np.float32).astype(np.float64)
    d = np.diff(sh, axis=1); torn = 1 + d > tau; g = 1 + d[torn]
    H, W = q.shape; e0, e1 = sh[:, 0], sh[:, -1]
    if strict: return (np.ceil(g).sum() + np.ceil(np.maximum(0, e0)).sum() + np.ceil(np.maximum(0, -e1)).sum()) / (H * W)
    return ((g - 1).sum() + np.maximum(0, e0).sum() + np.maximum(0, -e1).sum()) / (H * W)

def solve_budget(q, eta, kmax, tau, sign=-1.0, it=30, strict=False):
    """Largest kappa in [0,kmax] whose predicted hole fraction does not exceed eta (monotone => bisection)."""
    if hole_bound(q, kmax, tau, sign, strict) <= eta: return kmax
    lo, hi = 0.0, kmax
    for _ in range(it):
        m = .5 * (lo + hi)
        if hole_bound(q, m, tau, sign, strict) <= eta: lo = m
        else: hi = m
    return lo

# ---------------------------------------------------------------- flow
def _dis():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def flow(g0, g1, scale=0.5):
    h, w = g0.shape
    a, b = [cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for g in (g0, g1)]
    f = _dis().calc(a, b, None)
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / scale
_grid = {}
def warp(x, f, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE):
    h, w = f.shape[:2]
    if (h, w) not in _grid: _grid[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    X, Y = _grid[(h, w)]
    return cv2.remap(x, X + f[..., 0], Y + f[..., 1], interp, borderMode=border)

def flow_confidence(cur, prev, f, b, sp=12.0):
    """cur/prev gray uint8, f: t->t-1, b: t-1->t. Returns confidence in [0,1]."""
    bw = warp(b, f); e = ((f + bw) ** 2).sum(-1); m = (f ** 2).sum(-1) + (bw ** 2).sum(-1)
    c = np.exp(-e / (0.5 + 0.02 * m))
    p = np.abs(cur.astype(np.float32) - warp(prev, f).astype(np.float32))
    h, w = cur.shape; X, Y = _grid[(h, w)]
    inside = (X + f[..., 0] >= 0) & (X + f[..., 0] <= w - 1) & (Y + f[..., 1] >= 0) & (Y + f[..., 1] <= h - 1)
    return (c * np.exp(-(cv2.blur(p, (5, 5)) / sp) ** 2) * inside).astype(np.float32)

# ---------------------------------------------------------------- depth stabilisation
def fit_affine(x, y, w, lam=0.0, iters=4):
    """robust (IRLS/Huber) argmin sum w rho(a x + b - y) + lam*N*((a-1)^2 var + b^2)"""
    x = x[::4, ::4].ravel().astype(np.float64); y = y[::4, ::4].ravel().astype(np.float64); w0 = w[::4, ::4].ravel().astype(np.float64)
    if w0.sum() < 200: return 1.0, 0.0
    a, b = 1.0, 0.0; vx = x.var() + 1e-12
    for _ in range(iters):
        r = np.abs(a * x + b - y); k = 1.345 * 1.4826 * np.median(r) + 1e-6
        wi = w0 * np.minimum(1, k / np.maximum(r, 1e-9)); S = wi.sum(); L = lam * S
        A = np.array([[(wi * x * x).sum() + L * (vx + x.mean() ** 2), (wi * x).sum() + L * x.mean()], [(wi * x).sum() + L * x.mean(), S + L]])
        B = np.array([(wi * x * y).sum() + L * (vx + x.mean() ** 2), (wi * y).sum() + L * x.mean()])
        a, b = np.linalg.solve(A, B)
    return float(a), float(b)

class DepthStabiliser:
    def __init__(s, alpha=0.8, lam=0.02, affine=True, motion=True):
        s.alpha, s.lam, s.affine, s.motion = alpha, lam, affine, motion; s.prev = None
    def step(s, p, gray, fb=None):
        p = p.astype(np.float32)
        if s.prev is None: s.prev, s.pg = p, gray; return p
        if s.motion:
            f, b = fb if fb is not None else (flow(gray, s.pg), flow(s.pg, gray))
            c = flow_confidence(gray, s.pg, f, b); P = warp(s.prev, f)
        else: c = np.ones_like(p); P = s.prev
        if s.affine:
            a0, b0 = fit_affine(p, P, c, s.lam); p = a0 * p + b0
        # suppress history where it disagrees with the current structure
        sc = np.percentile(p, 95) - np.percentile(p, 5) + 1e-6
        if s.motion: c = c * np.exp(-((P - p) / (0.10 * sc)) ** 2)
        D = p + s.alpha * c * (P - p)
        s.prev, s.pg = D, gray
        return D

# ---------------------------------------------------------------- boundary snapping
def guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1); bl = lambda x: cv2.blur(x, k)
    mI, mp = bl(I), bl(p); a = (bl(I * p) - mI * mp) / (bl(I * I) - mI * mI + eps)
    return bl(a) * I + bl(mp - a * mI)
def snap(d, r=3, thr=1.0, k=1.0):
    """Collapse soft depth ramps to a step. d is disparity in px; pixels in a window whose range exceeds
    thr (px) move to the nearer of the local min / max through a smooth S-curve weight."""
    K = np.ones((2 * r + 1, 2 * r + 1), np.uint8); K1 = np.ones((3, 3), np.uint8)
    m, M = cv2.erode(d, K), cv2.dilate(d, K); R = M - m
    m, M = cv2.blur(m, (3, 3)), cv2.blur(M, (3, 3))
    hard = np.where(d > .5 * (m + M), M, m)
    w = np.clip((R - thr) / max(thr, 1e-6), 0, 1) * k
    return (d + w * (hard - d)).astype(np.float32)

# ---------------------------------------------------------------- hole filling
@njit(parallel=True, cache=True)
def bg_extend(img, z, hole, skip):
    """Fill each run of hole pixels from its background (farther) side, skipping `skip` mixed pixels."""
    H, W, C = img.shape; out = img.copy(); zo = z.copy()
    for y in prange(H):
        x = 0
        while x < W:
            if not hole[y, x]: x += 1; continue
            s = x
            while x < W and hole[y, x]: x += 1
            l, r = s - 1, x
            zl = z[y, l] if l >= 0 else 1e9; zr = z[y, r] if r < W else 1e9
            if l < 0 and r >= W: continue
            left = zl <= zr
            for k in range(s, x):
                j = l - (k - s) if left else r + (x - 1 - k)   # mirror the background texture
                lim = l - skip if left else r + skip
                j = min(j, lim) if left else max(j, lim)
                if left:
                    j = max(j, 0)
                    if hole[y, j] or z[y, j] > zl + 2.0: j = l
                    zo[y, k] = zl
                else:
                    j = min(j, W - 1)
                    if hole[y, j] or z[y, j] > zr + 2.0: j = r
                    zo[y, k] = zr
                for c in range(C): out[y, k, c] = img[y, j, c]
    return out, zo
