import cv2,numpy as np
def psnr(a,b,m=None):
    e=(a.astype(np.float32)-b.astype(np.float32))**2
    if m is not None:
        if m.sum()<50: return np.nan
        e=e[m]
    return 10*np.log10(255**2/max(e.mean(),1e-9))
def ssim(a,b):
    a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype(np.float32);b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY).astype(np.float32)
    G=lambda x:cv2.GaussianBlur(x,(11,11),1.5)
    A,B=G(a),G(b);va,vb,c=G(a*a)-A*A,G(b*b)-B*B,G(a*b)-A*B
    return float((((2*A*B+6.5025)*(2*c+58.5225))/((A*A+B*B+6.5025)*(va+vb+58.5225))).mean())
def terr(o1,o0,g1,g0):
    """temporal-difference error: |(O_t-O_{t-1})-(G_t-G_{t-1})|"""
    f=lambda x:x.astype(np.float32); return float(np.abs((f(o1)-f(o0))-(f(g1)-f(g0))).mean())
def siou(L,R,G,al=.75,thr=5):
    g=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    L,R,G=g(L),g(R),g(G); e=lambda x:cv2.Canny(x,100,200)>0
    iou=lambda p,q:(p&q).sum()/max((p|q).sum(),1)
    d=lambda x:cv2.absdiff(x,L)>thr
    return al*iou(e(G),e(R))+(1-al)*iou(d(G),d(R))
