import cv2,glob,numpy as np,os
DEV_TA=['carwelding','gascola','office2','oldtown']; DEV_K=['2011_09_26_drive_0005','2011_09_26_drive_0036','2011_09_26_drive_0101']
def clips(split,sets=('ta','k')):
    o=[]
    for s in sets:
        for c in sorted(glob.glob(f'data/{s}/*')):
            isd=os.path.basename(c) in DEV_TA+DEV_K
            if isd==(split=='dev'): o.append(c)
    return o
def sgbm(L,R,nd=192):
    m=cv2.StereoSGBM_create(0,nd,5,P1=8*25,P2=32*25,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return m.compute(cv2.cvtColor(L,cv2.COLOR_BGR2GRAY),cv2.cvtColor(R,cv2.COLOR_BGR2GRAY)).astype(np.float32)/16
def load(c,n=40):
    rd=lambda p:[cv2.imread(f) for f in sorted(glob.glob(f'{c}/{p}/*.png'))[:n]]
    L,R=rd('image_left'),rd('image_right'); P=np.load(c+'/da2.npy').astype(np.float32)[:n]
    if '/ta/' in c: G=[80/np.maximum(np.load(f),1e-3) for f in sorted(glob.glob(c+'/depth_left/*.npy'))[:n]]; G=[g.astype(np.float32) for g in G]; V=[np.ones_like(g,bool) for g in G]
    else:
        G=[sgbm(a,b) for a,b in zip(L,R)]; V=[g>1 for g in G]
    return dict(L=L,R=R,P=P,G=G,V=V)
def fit_clip(D,G,V):
    """one robust scale+shift per clip mapping depth to true disparity"""
    x=np.concatenate([d[::6,::6][v[::6,::6]] for d,v in zip(D,V)]).astype(np.float64); y=np.concatenate([g[::6,::6][v[::6,::6]] for g,v in zip(G,V)]).astype(np.float64)
    w=np.ones_like(x)
    for _ in range(15):
        a,b=np.polyfit(x,y,1,w=np.sqrt(w)); r=np.abs(a*x+b-y); k=1.345*1.4826*np.median(r)+1e-6; w=np.minimum(1,k/np.maximum(r,1e-9))
    return a,b,float(r.mean())
