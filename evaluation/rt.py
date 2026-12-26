import sys; sys.path.insert(0,'sd3d')
import time,cv2,numpy as np,numba,data,core,pipe,convert,json,torch
from smartdepth3d.core.pipeline import SmartDepthPipeline
from smartdepth3d.config import SmartDepthConfig
c='data/ta/hospital'; d=data.load(c); L=d['L'];P=d['P'];W=640
cv2.setNumThreads(4);numba.set_num_threads(4)
cv=convert.Converter(); T={k:[] for k in('stab','shape','budget','render','fill','ana')}; now=time.perf_counter
for t in range(24):
    a=now(); D=cv.st.step(P[t],cv2.cvtColor(L[t],cv2.COLOR_BGR2GRAY)); b=now(); q=convert.shape(D,W); e=now(); k=min(core.solve_budget(q,.01,W*.015,3.,s,strict=True) for s in(1.,-1.)); g=now()
    O=[core.render_torn(L[t].astype(np.float32),(s*k*q).astype(np.float32),q,3.) for s in(1.,-1.)]; h=now(); I=[core.bg_extend(o,z,x==0,0)[0].clip(0,255).astype(np.uint8) for o,z,x in O]; i=now(); convert.dubois(*I); j=now()
    if t>3: [T[n].append((y-x)*1e3) for n,x,y in(('stab',a,b),('shape',b,e),('budget',e,g),('render',g,h),('fill',h,i),('ana',i,j))]
m={k:float(np.median(v)) for k,v in T.items()}; tot=sum(m.values())
p=SmartDepthPipeline(SmartDepthConfig()); o=[]
for t in range(10): r=p.run(L[t],raw_depth=pipe.mm(P[t])); o.append(r.timings['total']*1e3)
torch.set_num_threads(4); n=convert.Depth('hf/da2s'); z=[]
for t in range(5): a=now(); n(L[t]); z.append((now()-a)*1e3)
f=lambda x:f'{x:.0f}' if x>=10 else f'{x:.1f}'
json.dump(dict(m=m,macros=dict(rtStab=f(m['stab']),rtShape=f(m['shape']),rtBudget=f(m['budget']),rtRender=f(m['render']),rtFill=f(m['fill']),rtAna=f(m['ana']),rtTot=f(tot),rtOrig=f(np.median(o[2:])),rtNet=f(np.median(z[1:])))),open('rt.json','w')); print(open('rt.json').read())
