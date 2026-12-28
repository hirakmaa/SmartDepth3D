import sys; sys.path.insert(0,'sd3d')
import glob,json,cv2,torch,lp,os,data
torch.set_num_threads(4); r={}
for c in data.clips('dev'):
    n=os.path.basename(c)
    for t in(4,12,20,28,36):
        fr=lp.feats(cv2.imread(sorted(glob.glob(f'{c}/image_right/*.png'))[t]))
        for f in sorted(glob.glob(f'sens/{n}_t*_{t:02d}.png')): r[os.path.basename(f)[:-4]]=float(lp.lpf(lp.feats(cv2.imread(f)),fr))
    print(n,flush=True); json.dump(r,open('sens_lpips.json','w'))
