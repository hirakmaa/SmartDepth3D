import sys,glob,os,time,cv2,torch,numpy as np
sys.path.insert(0,'ext/vda'); torch.set_num_threads(4)
from video_depth_anything.video_depth import VideoDepthAnything
m=VideoDepthAnything(encoder='vits',features=64,out_channels=[48,96,192,384]); m.load_state_dict(torch.load('hf/vda/video_depth_anything_vits.pth',map_location='cpu'),strict=True); m.eval()
for c in sorted(glob.glob('data/ta/*'))+sorted(glob.glob('data/k/*')):
    if os.path.exists(c+'/vda.npy'): continue
    t=time.time(); F=np.stack([cv2.imread(f)[:,:,::-1] for f in sorted(glob.glob(c+'/image_left/*.png'))])
    d,_=m.infer_video_depth(F,30,input_size=518,device='cpu',fp32=True)
    np.save(c+'/vda.npy',d.astype(np.float16)); print(c,d.shape,round(time.time()-t,1),flush=True)
