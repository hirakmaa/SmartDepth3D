import sys; sys.path.insert(0,'sd3d')
import cv2,numpy as np,core,data,convert,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':7,'pdf.fonttype':42})
cl=[('data/ta/seasidetown',24),('data/k/2011_09_29_drive_0071',24)]
f,a=plt.subplots(2,4,figsize=(7.1,2.75),constrained_layout=True,height_ratios=[.75,.42])
for r,(c,T) in enumerate(cl):
    d=data.load(c); cv=convert.Converter(.01,.03)
    for t in range(T+1): l,rr,i=cv.frame(d['L'][t],d['P'][t])
    D=cv.st.prev; W=D.shape[1]; q=convert.shape(D,W); L=d['L'][T]; m=np.full(L.shape,245,np.uint8)
    for sg,col in((1.,(37,125,224)),(-1.,(244,114,48))): m[core.render_torn(L.astype(np.float32),(sg*cv.k*q).astype(np.float32),q,3.)[2]==0]=col
    print(c,i)
    for j,(im,n) in enumerate(((L[:,:,::-1],'Input frame'),(q,'Disparity shape (bright = near)'),(m,f'Missing pixels before filling'),(convert.dubois(l,rr)[:,:,::-1],'Anaglyph'))):
        a[r,j].imshow(im,cmap='gray' if j==1 else None); a[r,j].set_xticks([]);a[r,j].set_yticks([])
        if r==0: a[r,j].set_title(n,fontsize=7)
    a[r,2].set_xlabel(f"left {i['holes'][0]*100:.2f}%, right {i['holes'][1]*100:.2f}%; parallax {i['parallax']*100:.1f}%",fontsize=6.5)
f.savefig('paper/fig_ana.pdf',dpi=300)
