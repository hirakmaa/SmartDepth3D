# adaptive parallax, temporal stability, budget curve and runtime figures
import json,re,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src=open('figs2.py').read(); exec(src[src.index('plt.rcParams'):src.index('E=json')])
E=json.load(open('extra_test.json')); C=np.array([x['ctl'] for x in E]); N={}
# adaptive parallax: per data set the clip whose admissible parallax varies most and the one with median variation
v=np.array([np.ptp(np.log(c[:,0])) for c in C]); pick=[]
for s in('/ta/','/k/'):
    i=[j for j,x in enumerate(E) if s in x['clip']]; o=sorted(i,key=lambda j:v[j]); pick+=[o[-1],o[len(o)//2]]
f,a=plt.subplots(2,4,figsize=(7.1,3.0),constrained_layout=True,sharex=True,sharey='row'); t=np.arange(40)
for j,p in enumerate(pick):
    c=C[p]; print(C[p][:,:2].max(),E[p]['clip'],v[p].round(2),(c[:,3]>1).sum()); d='TartanAir' if '/ta/' in E[p]['clip'] else 'KITTI'
    a[0,j].plot(t,c[:,0],color=G,lw=1.1,label='admissible $2\\kappa^*_t$'); a[0,j].plot(t,c[:,1],color=B,lw=1.6,label='applied $2\\kappa_t$'); a[0,j].plot([0,39],[2.8]*2,color=O,lw=1.2,label='fixed setting')
    a[1,j].plot(t,c[:,3],color=O,lw=1.2,label='fixed setting'); a[1,j].plot(t,c[:,2],color=B,lw=1.6,label='controller'); a[1,j].axhline(1,color=K,lw=.8,ls='--',label='budget')
    a[0,j].set(title=f"({'abcd'[j]}) {d}, {'largest' if j%2==0 else 'median'}",xlim=(0,39),ylim=(0,None)); a[1,j].set(xlabel='Frame',ylim=(0,None)); a[0,j].grid(); a[1,j].grid()
for x in a[0]: x.title.set_fontsize(7.2); x.set_ylim(0,8.4)
a[0,0].set_ylabel('Parallax (% of width)'); a[1,0].set_ylabel('Missing pixels (%)'); a[0,3].legend(loc='upper right',labelspacing=.25); a[1,3].legend(loc='upper right',labelspacing=.25); f.savefig('paper/fig_adapt.pdf')
N['adOver']=int((C[pick[2]][:,3]>1).sum())
# temporal stability
M=(('orig',O,'v1 refinement','-','s'),('raw',G,'network alone','-','^'),('stab',B,'proposed stabilizer','-','o'),('vda',K,'Video Depth Anything','--','D'))
f,a=plt.subplots(1,2,figsize=(7.1,2.2),constrained_layout=True,width_ratios=[1,1.25]); S={k:np.array([x['terr'][k] for x in E]) for k,*_ in M}; od=np.argsort(S['raw'].mean(1))
for k,c,n,l,mk in M:
    a[0].plot(range(1,40),S[k].mean(0),l,color=c,lw=1.4,label=n); a[1].plot(np.arange(1,24),S[k].mean(1)[od],mk,color=c,ms=4,mec='w',mew=.4,label=n)
a[0].set(title='(a) Average over clips',xlabel='Frame',ylabel='Temporal error (‰ of width)',ylim=(0,None),xlim=(1,39)); a[0].legend(loc='lower left',ncols=2,labelspacing=.25,columnspacing=1); a[1].set(title='(b) Average over frames',xlabel='Held-out clip (sorted by error of the network)',ylabel='Temporal error (‰ of width)',ylim=(0,None),xlim=(.3,23.7)); a[1].set_yscale('log'); a[1].set_ylim(.25,20); a[1].set_yticks([.3,1,3,10],['0.3','1','3','10']); a[1].minorticks_off(); a[1].legend(loc='upper left',ncols=2,columnspacing=1); [x.grid() for x in a]; f.savefig('paper/fig_stability.pdf')
print('orig>raw clips',(S['orig'].mean(1)>S['raw'].mean(1)).sum(),'stab<raw',(S['stab'].mean(1)<S['raw'].mean(1)).sum()); N['tsOrigW']=int((S['orig'].mean(1)>S['raw'].mean(1)).sum()); N['tsVda']=int((S['vda'].mean(1)<S['stab'].mean(1)).sum())
# budget
A=np.array([x['eta'] for x in json.load(open('eta.json'))]).reshape(23,5,-1,3); e=A[0,0,:,0]; q=np.percentile(A[...,1].mean(1),[25,50,75],axis=0); fl=A.reshape(-1,len(e),3)
f,a=plt.subplots(1,2,figsize=(3.5,1.95),constrained_layout=True)
a[0].fill_between(e,q[0],q[2],color=B,alpha=.18,lw=0,label='middle half of clips'); a[0].plot(e,q[1],'o-',color=B,ms=3,lw=1.3,label='median'); a[0].axhline(10,color=K,lw=.8,ls=':'); a[0].text(.1,10.15,'cap',fontsize=6.3); a[0].set(title='(a) Achievable strength',xlabel='Hole budget $\\eta$ (%)',ylabel='Total parallax (% of width)',xlim=(0,5),ylim=(0,11.5)); a[0].legend(loc='lower right')
a[1].plot([0,5],[0,5],'--',color=K,lw=1,label='budget'); a[1].plot(e,fl[...,2].max(0),'s-',color=O,ms=3,lw=1.2,label='largest'); a[1].plot(e,np.median(fl[...,2],0),'o-',color=B,ms=3,lw=1.2,label='median'); a[1].set(title='(b) Budget used',xlabel='Hole budget $\\eta$ (%)',ylabel='Missing pixels (%)',xlim=(0,5),ylim=(0,5)); a[1].legend(loc='upper left'); [x.grid() for x in a]; f.savefig('paper/fig_eta.pdf')
N['etN']=fl[...,0].size; N['etV']=int((fl[...,2]>fl[...,0]+1e-9).sum()); I=lambda x:int(np.argmin(abs(e-x)))
for n,x in(('etA',.5),('etB',1),('etC',2),('etD',3)): N[n]=f'{q[1][I(x)]:.1f}'
N['etCap']=f'{(fl[:,I(3),1]>9.99).mean()*100:.0f}'
# runtime: median of three runs
R=[json.load(open(f'rt2_{i}.json')) for i in(1,2,3)]; K6=('stab','shape','budget','render','fill','ana'); md=lambda g:float(np.median([g(r) for r in R])); rs=list(R[0]['res'])
m={k:md(lambda r:r['res']['640x480'][k]) for k in K6}; tot=md(lambda r:sum(r['res']['640x480'].values())); v1={k:md(lambda r:r['v1'][k]) for k in('refinement','disparity','stereo_render','anaglyph','total')}; net=md(lambda r:r['net'])
fm=lambda x:f'{x:.0f}' if x>=10 else f'{x:.1f}'
for n,x in(('rtStab',m['stab']),('rtShape',m['shape']),('rtBudget',m['budget']),('rtRender',m['render']),('rtFill',m['fill']),('rtAna',m['ana']),('rtTot',tot),('rtOrig',v1['total']),('rtNet',net),('rvRef',v1['refinement']),('rvRen',v1['stereo_render'])): N[n]=fm(x)
N['rtNetLo'],N['rtNetHi']=fm(min(r['net'] for r in R)),fm(max(r['net'] for r in R)); N['rtShare']=f'{100*m["budget"]/tot:.0f}'
Tt={k:md(lambda r:sum(r['res'][k].values())) for k in rs}; N['rtHD']=fm(Tt['1920x1080'])
f,a=plt.subplots(1,2,figsize=(7.1,1.95),constrained_layout=True,width_ratios=[1.7,1])
def bar(y,parts):
    x=0
    for n,w,c,tc in parts:
        a[0].barh(y,w,left=x,color=c,height=.56,edgecolor='w',lw=1); 
        if w>9: a[0].text(x+w/2,y,n if w>14 else n,ha='center',va='center',fontsize=5.8,color=tc)
        x+=w
    a[0].text(x+2,y,f'{x:.0f} ms',va='center',fontsize=6.5)
bar(1,[('refinement',v1['refinement'],'#f47230',K),('',v1['disparity'],'#c9c7c0',K),('splatting and inpainting',v1['stereo_render'],'#f9b48f',K),('',v1['anaglyph'],'#c9c7c0',K)])
cs=['#0f3a70','#257de0','#e0a100','#5da3ec','#9cc6f5','#c9c7c0']; bar(0,[('stabilizer' if k=='stab' else '',m[k],c,'w') for k,c in zip(K6,cs)])
from matplotlib.patches import Patch
a[0].legend(handles=[Patch(color=c,label=f'{l} {fm(m[k])}') for k,c,l in zip(K6,cs,('stabilizer','shape, snapping','hole controller','rendering','hole filling','anaglyph'))],loc='lower right',ncols=2,fontsize=5.9,title='Proposed, ms',title_fontsize=6.2,columnspacing=1,labelspacing=.25,handlelength=1,bbox_to_anchor=(1.0,-.02))
a[0].set(title='(a) Time per frame after depth estimation, 640 x 480',yticks=[0,1],yticklabels=['Proposed','v1'],xlabel='Milliseconds',xlim=(0,205),ylim=(-.5,1.45)); a[0].grid(axis='x'); a[0].set_axisbelow(True)
px=np.array([np.prod([int(z) for z in k.split('x')]) for k in rs])/1e6; o=np.argsort(px); yy=np.array([Tt[k] for k in rs]); a[1].plot(px[o],yy[o],'o-',color=B,ms=4,lw=1.3); [a[1].annotate(rs[i].replace('x',' x '),(px[i],yy[i]),xytext=(-4,4),textcoords='offset points',ha='right',fontsize=5.9) for i in o[2:]]
a[1].set(title='(b) Growth with resolution',xlabel='Megapixels per frame',ylabel='Milliseconds',xlim=(0,2.2),ylim=(0,None)); a[1].grid(); f.savefig('paper/fig_runtime.pdf')
print(N,Tt,v1)
open('paper/numbers3.tex','w').write('\n'.join('\\%s{\\%s}{\\ensuremath{%s}}'%('renewcommand' if k in('rtStab','rtShape','rtBudget','rtRender','rtFill','rtAna','rtTot','rtOrig','rtNet') else 'newcommand',k,x) for k,x in N.items()))
