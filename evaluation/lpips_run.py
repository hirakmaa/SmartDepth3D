import sys; sys.path.insert(0,'sd3d')
import glob,os,json,cv2,torch,lp,time,numpy as np
torch.set_num_threads(4); part=int(sys.argv[1]); T=time.time()
MAIN=['copy','orig','backward','hard','softmax','vda+softmax','ours','ours+vda']
for d in sorted(glob.glob('out/*')):
    p=d+'/lpips.json'; res=json.load(open(p)) if os.path.exists(p) else {}
    src=json.load(open(d+'/r.json')); 
    for t in (4,12,20,28,36):
        todo=[k for k in src['img'] if (k in MAIN)==(part==1) and f'{k}|{t}' not in res]
        if not todo: continue
        fr=lp.feats(cv2.imread(f"{src['clip']}/image_right/{t:04d}.png"))
        for k in todo: res[f'{k}|{t}']=lp.lpf(lp.feats(cv2.imread(f'{d}/{k.replace(":","_").replace(" ","-")}_{t:02d}.png')),fr)
        json.dump(res,open(p,'w'))
    print(d,round(time.time()-T),flush=True)
