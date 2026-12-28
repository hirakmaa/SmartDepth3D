import sys; sys.path.insert(0,'sd3d')
import json,numpy as np,data,core,pipe
c='data/ta/office'; d=data.load(c); F=pipe.flows(d['L']); t=20; o={}
for n,x in(('raw',pipe.depth_seq('raw',d)),('orig',pipe.depth_seq('orig',d)),('snap',pipe.depth_seq('x',d,F,lam=1.,alpha=.8))):
    a,b,_=data.fit_clip(x,d['G'],d['V']); y=(a*x[t]+b).astype(np.float32); o[n]=core.snap(y,3,4.) if n=='snap' else y
o['gt']=d['G'][t]; y=240; W=640
# window of 260 columns with the largest exact step on the middle row
s=np.abs(np.diff(o['gt'][y])); p=int(np.argmax(s)); x0=int(np.clip(p-130,0,W-260)); print(p,s.max(),x0)
json.dump({'x0':x0,**{k:v[y,x0:x0+260].tolist() for k,v in o.items()}},open('profile.json','w'))
