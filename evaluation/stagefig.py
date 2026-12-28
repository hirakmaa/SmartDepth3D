import sys; sys.path.insert(0,'sd3d')
import cv2,numpy as np,core,data,convert,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':7,'pdf.fonttype':42})
cl=[('data/ta/seasidetown',24),('data/ta/office',24),('data/k/2011_09_26_drive_0091',24),('data/k/2011_09_29_drive_0071',24)]
f,a=plt.subplots(4,6,figsize=(7.1,3.55),constrained_layout=True,height_ratios=[.75,.75,.36,.36]); f.get_layout_engine().set(w_pad=.01,h_pad=.012,wspace=.01,hspace=.01)
for r,(c,T) in enumerate(cl):
    d=data.load(c); cv=convert.Converter(.01,.03)
    for t in range(T+1): l,rr,i=cv.frame(d['L'][t],d['P'][t])
    D=cv.st.prev; W=D.shape[1]; q=convert.shape(D,W); L=d['L'][T]; V=[]
    for sg,col in((1.,(37,125,224)),(-1.,(244,114,48))):
        o,z,h=core.render_torn(L.astype(np.float32),(sg*cv.k*q).astype(np.float32),q,3.); o=o.clip(0,255).astype(np.uint8)[:,:,::-1].copy(); o[h==0]=col; V.append(o)
    print(c,i)
    for j,(im,n) in enumerate(((L[:,:,::-1],'1. Input frame'),(d['P'][T],'2. Network depth'),(q,'3. Stable, snapped shape'),(V[0],'4. Left view, holes'),(V[1],'5. Right view, holes'),(convert.dubois(l,rr)[:,:,::-1],'6. Filled, anaglyph'))):
        a[r,j].imshow(im,cmap='gray' if j in(1,2) else None); a[r,j].set_xticks([]);a[r,j].set_yticks([]); [s.set_linewidth(.4) for s in a[r,j].spines.values()]
        if r==0: a[r,j].set_title(n,fontsize=6.8,pad=3)
    for j,k in((3,0),(4,1)): a[r,j].set_xlabel(f"{i['holes'][k]*100:.2f}% missing",fontsize=6.2,labelpad=1.5)
    a[r,5].set_xlabel(f"parallax {i['parallax']*100:.1f}% of width",fontsize=6.2,labelpad=1.5)
f.savefig('paper/fig_stages.pdf',dpi=300)
