import sys; sys.path.insert(0,'/home/user/mrkrishnendumalick/2dto3d')
import cv2,numpy as np,core,data,metrics as M
from smartdepth3d.core.stereo import soft_splat,hard_splat
from smartdepth3d.core.refiner import DepthRefiner
from smartdepth3d.config import StereoCfg,RefineCfg
def mm(d): return ((d-d.min())/(np.ptp(d)+1e-8)).astype(np.float32)
def gray(L): return [cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in L]
def flows(L):
    g=gray(L); return g,[None]+[(core.flow(g[t],g[t-1]),core.flow(g[t-1],g[t])) for t in range(1,len(g))]
def depth_seq(kind,d,F=None,**k):
    P=d['P']
    if kind=='raw': return [p for p in P]
    if kind=='raw01': return [mm(p) for p in P]
    if kind=='orig': r=DepthRefiner(RefineCfg()); return [r.process(mm(p)) for p in P]
    g,f=F; s=core.DepthStabiliser(**k); return [s.step(p,g[t],f[t]) for t,p in enumerate(P)]
def telea(im,h,r=4): return cv2.inpaint(im,h.astype(np.uint8)*255,r,cv2.INPAINT_TELEA)
_sc=StereoCfg()
def render(kind,L,G,sn=None,tau=3.,fill='telea'):
    """G: disparity (px, near=large). returns right view and hole mask"""
    if kind=='orig': im,_,h=soft_splat(L,mm(G),-G,_sc); return telea(im,h),h
    if kind=='hard': im,h=hard_splat(L,mm(G),-G); return telea(im,h),h
    if kind=='backward':
        H,W=G.shape;X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); return cv2.remap(L,X+G,Y,1,borderMode=cv2.BORDER_REPLICATE),np.zeros((H,W),bool)
    if sn: G=core.snap(G,*sn)
    o,z,hit=core.render_torn(L.astype(np.float32),-G,G,tau); h=hit==0; o=o.clip(0,255).astype(np.uint8)
    if fill=='telea': o=telea(o,h)
    elif fill=='bg': o=core.bg_extend(o.astype(np.float32),z,h,0)[0].astype(np.uint8)
    return o,h
