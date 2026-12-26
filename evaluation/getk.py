import sys,os
from remotezip import RemoteZip
d=sys.argv[1]; N=40; day=d[:10]
u=f'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{d}/{d}_sync.zip'
with RemoteZip(u) as z:
    ns=z.namelist()
    for cam,p in [('image_02','image_left'),('image_03','image_right')]:
        f=sorted(n for n in ns if f'/{cam}/data/' in n and n.endswith('.png')); s=max(0,len(f)//2-N//2)
        os.makedirs(f'data/k/{d}/{p}',exist_ok=True)
        for k,n in enumerate(f[s:s+N]): open(f'data/k/{d}/{p}/{k:04d}.png','wb').write(z.read(n))
    print(d,s,len(f),flush=True)
open(f'data/k/{d}/src.txt','w').write(f'{d} start {s} n {N}')
