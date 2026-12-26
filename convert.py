"""SmartDepth3D (hole-budgeted) command-line converter.
python convert.py input.mp4 out_dir [--budget 0.01] [--max-parallax 0.03] [--model depth-anything/Depth-Anything-V2-Small-hf]"""
import argparse, os, cv2, numpy as np, torch
import core
TAU = 3.0
DL = np.array([[0.4561, 0.4560, 0.1499], [-0.0434, -0.0898, -0.0128], [-0.0048, -0.0980, -0.0139]], np.float32)
DR = np.array([[-0.0551, -0.0551, -0.0117], [0.3745, 0.7346, 0.0100], [-0.0177, 0.0426, 1.2777]], np.float32)

def dubois(l, r):
    f = lambda x: x[:, :, ::-1].astype(np.float32) / 255
    return (np.clip(f(l) @ DL.T + f(r) @ DR.T, 0, 1)[:, :, ::-1] * 255 + .5).astype(np.uint8)

class Depth:
    def __init__(s, name, short=518):
        from transformers import AutoModelForDepthEstimation
        s.dev = 'cuda' if torch.cuda.is_available() else 'cpu'; s.short = short
        s.m = AutoModelForDepthEstimation.from_pretrained(name).eval().to(s.dev)
    def __call__(s, bgr):
        h, w = bgr.shape[:2]; k = s.short / min(h, w); H, W = [int(round(v * k / 14)) * 14 for v in (h, w)]
        x = cv2.resize(bgr[:, :, ::-1], (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        with torch.inference_mode():
            d = s.m(pixel_values=torch.from_numpy(x.transpose(2, 0, 1))[None].to(s.dev)).predicted_depth
            return torch.nn.functional.interpolate(d[:, None], size=(h, w), mode='bilinear', align_corners=True)[0, 0].cpu().numpy()

def shape(D, W):
    lo, hi = np.percentile(D, [1, 99]); q = (np.clip((D - lo) / (hi - lo + 1e-8), 0, 1) - .5).astype(np.float32)
    ref = W * .03                                   # snapping is evaluated at a reference parallax of 3 % of the width
    return (core.snap(q * ref, 3, 4.) / ref).astype(np.float32)

class Converter:
    def __init__(s, budget=.01, max_parallax=.03, release=.02, cut=28.):
        s.eta, s.mp, s.rel, s.cut = budget, max_parallax, release, cut; s.reset()
    def reset(s): s.st = core.DepthStabiliser(alpha=.8, lam=1.); s.k = None; s.th = None
    def frame(s, bgr, p):
        H, W = p.shape; g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); th = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if s.th is not None and np.abs(th - s.th).mean() > s.cut: s.reset()
        s.th = th; q = shape(s.st.step(p, g), W)
        k = min(core.solve_budget(q, s.eta, W * s.mp / 2, TAU, sg, strict=True) for sg in (1., -1.))
        s.k = k if s.k is None else min(k, s.k * (1 + s.rel)); out = []; holes = []
        for sg in (1., -1.):
            o, z, hit = core.render_torn(bgr.astype(np.float32), (sg * s.k * q).astype(np.float32), q, TAU)
            h = hit == 0; holes.append(float(h.mean())); out.append(core.bg_extend(o, z, h, 0)[0].clip(0, 255).astype(np.uint8))
        assert max(holes) <= s.eta + 1e-9, 'hole budget violated'
        return out[0], out[1], dict(parallax=2 * s.k / W, holes=holes)

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('input'); a.add_argument('out'); a.add_argument('--budget', type=float, default=.01)
    a.add_argument('--max-parallax', type=float, default=.03); a.add_argument('--model', default='depth-anything/Depth-Anything-V2-Small-hf'); a = a.parse_args()
    os.makedirs(a.out, exist_ok=True); net = Depth(a.model); cv = Converter(a.budget, a.max_parallax); cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25; W = None; n = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        l, r, i = cv.frame(f, net(f)); n += 1
        if W is None:
            h, w = f.shape[:2]; cc = cv2.VideoWriter_fourcc(*'mp4v')
            W = [cv2.VideoWriter(f'{a.out}/{n_}.mp4', cc, fps, s_) for n_, s_ in (('anaglyph', (w, h)), ('side_by_side', (2 * w, h)))]
        W[0].write(dubois(l, r)); W[1].write(np.hstack([l, r]))
        print(f"frame {n}: parallax {i['parallax']*100:.2f}% width, missing L/R {i['holes'][0]*100:.3f}/{i['holes'][1]*100:.3f}%", flush=True)
    [x.release() for x in W or []]
