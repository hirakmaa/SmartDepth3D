import cv2,numpy as np,glob,os,json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':7,'pdf.fonttype':42})
rows=[('data/ta/seasidetown',20),('data/ta/hospital',12),('data/k/2011_09_26_drive_0095',20),('data/k/2011_09_29_drive_0071',20)]
cols=[('True right view',None),('SmartDepth3D v1','orig'),('Hard z-buffer + Telea','hard'),('Softmax splat + Telea','softmax'),('Proposed','ours')]
boxes=json.load(open('boxes.json'))
f,a=plt.subplots(len(rows),6,figsize=(7.1,4.55),constrained_layout=True)
for i,(c,t) in enumerate(rows):
    R=cv2.imread(f'{c}/image_right/{t:04d}.png')[:,:,::-1]; x,y,w,h=boxes[c]
    Rf=R.copy(); 
    ch,cw=R.shape[:2]; tw=min(cw,int(ch*4/3)); x0=int(np.clip(x+w/2-tw/2,0,cw-tw)); cv2.rectangle(Rf,(x,y),(x+w,y+h),(255,90,20),3)
    a[i,0].imshow(Rf[:,x0:x0+tw])
    for j,(n,k) in enumerate(cols):
        im=R if k is None else cv2.imread(f"out/{c.replace('/','_')}/{k}_{t:02d}.png")[:,:,::-1]
        a[i,j+1].imshow(im[y:y+h,x:x+w],interpolation='nearest')
        if i==0: a[i,j+1].set_title(n,fontsize=7)
    if i==0: a[i,0].set_title('True right view (full)',fontsize=7)
for x in a.ravel(): x.set_xticks([]);x.set_yticks([])
f.savefig('paper/fig_qual.pdf',dpi=300)
