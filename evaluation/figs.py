import json,glob,os,sys,numpy as np,cv2,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.edgecolor':'#898781','grid.color':'#e1e0d9','grid.linewidth':.5,'pdf.fonttype':42,'xtick.color':'#52514e','ytick.color':'#52514e','axes.titlesize':7.5,'axes.titleweight':'bold','axes.titlelocation':'left'})
B,O,G='#257de0','#f47230','#898781'
r=json.load(open('budget.json')); S=np.array(sum([x['S'] for x in r],[])); est=S[:,2:4].ravel()*100; st=S[:,4:6].ravel()*100; h=S[:,6:8].ravel()*100; pc=np.repeat(S[:,1],2)
f,a=plt.subplots(1,2,figsize=(3.5,1.95),constrained_layout=True)
for x,t,ax,c in ((st,'(a) Proven bound',a[0],B),(est,'(b) Estimate',a[1],B)):
    ax.plot(x,h,'.',ms=2.2,alpha=.35,color=c,mec='none'); m=x.max()*1.03; M=h.max()*1.08; ax.plot([0,M],[0,M],'-',lw=1,color='#0b0b0b'); ax.set(title=t,xlabel='Predicted (%)',xlim=(0,m),ylim=(0,M)); ax.grid()
a[0].set_ylabel('Measured missing pixels (%)'); a[0].text(h.max()*.86,h.max()*.6,'line: measured\n= predicted',color='#52514e',fontsize=6); f.savefig('paper/fig_bound.pdf')
f,a=plt.subplots(1,2,figsize=(7.1,2.15),constrained_layout=True,width_ratios=[1.35,1])
k='0.01_1'; n=len(r); order=np.argsort([np.mean([b[k][0] for b in x['B']]) for x in r]); 
for i,j in enumerate(order):
    b=r[j]['B']; fx=np.array([q['fixed'] for q in b])*100; bu=np.array([q[k][1] for q in b])*100
    for y,c,dx in ((fx,O,-.17),(bu,B,.17)): a[0].plot([i+1+dx]*2,[y.min(),y.max()],'-',color=c,lw=1.6,solid_capstyle='round'); a[0].plot(i+1+dx,y.mean(),'o',ms=3.4,color=c,mec='w',mew=.5)
    p=np.array([q[k][0] for q in b]); a[1].plot([i+1]*2,[p.min(),p.max()],'-',color=B,lw=1.6,solid_capstyle='round'); a[1].plot(i+1,p.mean(),'o',ms=3.4,color=B,mec='w',mew=.5)
a[0].axhline(1,color='#0b0b0b',lw=.8,ls='--'); a[0].text(n+.6,1.04,'budget 1%',ha='right',va='bottom',fontsize=6.5)
a[0].plot([],[],'o-',color=O,ms=3.4,label='fixed parallax, 2.8% of width'); a[0].plot([],[],'o-',color=B,ms=3.4,label='proposed controller'); a[0].legend(frameon=False,loc='upper right',fontsize=6.5)
a[0].set(title='(a) Missing pixels, worse eye',ylabel='% of frame',xlabel='Held-out clip (sorted by admissible parallax)',ylim=(0,None),xlim=(.3,n+.7)); a[0].grid(axis='y')
a[1].axhline(2.8,color=O,lw=1.2); a[1].text(1,2.88,'fixed setting',color='#52514e',fontsize=6.5,va='bottom'); a[1].set(title='(b) Parallax chosen by the controller',ylabel='% of image width',xlabel='Held-out clip (same order)',ylim=(0,None),xlim=(.3,n+.7)); a[1].grid(axis='y'); f.savefig('paper/fig_budget.pdf')
if len(sys.argv)>1:
    R=[(json.load(open(d+'/r.json')),json.load(open(d+'/lpips.json'))) for d in sorted(glob.glob('out/*'))]
    def L(l,k): return np.mean([v for q,v in l.items() if q.split('|')[0]==k])
    f,a=plt.subplots(1,3,figsize=(7.1,2.35),constrained_layout=True)
    for ax,(t,g) in zip(a,(('(a) LPIPS, lower is better',lambda x,k:L(x[1],k)),('(b) PSNR (dB), higher is better',lambda x,k:x[0]['img'][k][0]),('(c) Temporal error, lower is better',lambda x,k:x[0]['img'][k][5]))):
        for s,c,mk,lab in (('ta',B,'o','TartanAir'),('k',O,'s','KITTI')):
            X=[x for x in R if f'/{s}/' in x[0]['clip']]; ax.plot([g(x,'orig') for x in X],[g(x,'ours') for x in X],mk,ms=4.5,color=c,mec='w',mew=.5,label=lab)
        v=[g(x,k) for x in R for k in('orig','ours')]; lo,hi=min(v),max(v); p=.05*(hi-lo); ax.plot([lo-p,hi+p],[lo-p,hi+p],color='#0b0b0b',lw=.8); ax.set(title=t,xlabel='SmartDepth3D v1',xlim=(lo-p,hi+p),ylim=(lo-p,hi+p)); ax.grid()
    a[0].set_ylabel('Proposed'); a[0].legend(frameon=False,loc='upper left',fontsize=6.5); f.savefig('paper/fig_paired.pdf')
