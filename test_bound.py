"""Property test: rendered hole fraction never exceeds the bound, bound is monotone, budget is respected."""
import numpy as np, core
def test_bound():
    r = np.random.default_rng(0)
    for n in range(300):
        H, W = 6, int(r.integers(20, 200)); q = np.repeat(r.uniform(-.5, .5, (H, W // 4 + 1)), 4, 1)[:, :W].astype(np.float32)
        if n % 3 == 0: q = np.cumsum(r.normal(0, .02, (H, W)), 1).clip(-.5, .5).astype(np.float32)
        img = r.uniform(0, 255, (H, W, 3)).astype(np.float32); last = {1.: 0, -1.: 0}
        for k in (0, .5, 2, 7, 19, 40):
            for s in (1., -1.):
                hit = core.render_torn(img, (s * k * q).astype(np.float32), q, 3.)[2]; b = core.hole_bound(q, k, 3., s, True)
                assert (hit == 0).mean() <= b + 1e-12; assert b >= last[s] - 1e-12; last[s] = b
        for s in (1., -1.):
            k = core.solve_budget(q, .05, 40., 3., s, strict=True)
            assert (core.render_torn(img, (s * k * q).astype(np.float32), q, 3.)[2] == 0).mean() <= .05
if __name__ == '__main__': test_bound(); print('ok')
