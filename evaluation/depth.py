import torch,cv2,numpy as np,glob,os,time,sys
from transformers import AutoModelForDepthEstimation
torch.set_num_threads(4)
m=AutoModelForDepthEstimation.from_pretrained('hf/da2s').eval()
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
def prep(p,short):
    im=cv2.imread(p)[:,:,::-1]; h,w=im.shape[:2]; s=short/min(h,w)
    H,W=[int(round(v*s/14))*14 for v in (h,w)]
    x=cv2.resize(im,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    return torch.from_numpy(((x-mean)/std).transpose(2,0,1)),(h,w)
clips=sorted(glob.glob('data/ta/*'))+sorted(glob.glob('data/k/*'))
with torch.inference_mode():
  for c in clips:
    if not os.path.isdir(c+'/image_right') or os.path.exists(c+'/da2.npy'): continue
    f=sorted(glob.glob(c+'/image_left/*.png')); out=[]; t=time.time()
    for i in range(0,len(f),4):
        P=[prep(p,518 if '/ta/' in c else 308) for p in f[i:i+4]]
        d=m(pixel_values=torch.stack([p[0] for p in P])).predicted_depth
        d=torch.nn.functional.interpolate(d[:,None],size=P[0][1],mode='bilinear',align_corners=True)[:,0]
        out.append(d.numpy().astype(np.float16))
    np.save(c+'/da2.npy',np.concatenate(out)); print(c,len(f),round(time.time()-t,1),flush=True)
