import warnings; warnings.filterwarnings('ignore')
import torch,lpips,numpy as np
from safetensors.torch import load_file
_n=None
def net():
    global _n
    if _n is None:
        n=lpips.LPIPS(net='vgg',pretrained=False,pnet_rand=True,verbose=False); n.load_state_dict(torch.load(lpips.__path__[0]+'/weights/v0.1/vgg.pth',map_location='cpu',weights_only=False),strict=False); sd=load_file('/home/user/w/hf/vgg16/model.safetensors'); k=0
        for name,p in n.net.named_parameters():
            idx=name.split('.',1)[1]; src=sd['features.'+idx]; assert src.shape==p.shape,(name,src.shape); p.data.copy_(src); k+=1
        assert k==26; _n=n.eval()
    return _n
def lp(a,b):
    f=lambda x:torch.from_numpy(x[:,:,::-1].copy()).permute(2,0,1)[None].float()/127.5-1
    with torch.inference_mode(): return float(net()(f(a),f(b)))
def feats(x):
    n=net(); f=lambda x:torch.from_numpy(x[:,:,::-1].copy()).permute(2,0,1)[None].float()/127.5-1
    with torch.inference_mode():
        o=n.net.forward(n.scaling_layer(f(x))); return [lpips.normalize_tensor(v) for v in o]
def lpf(fa,fb):
    n=net()
    with torch.inference_mode(): return float(sum(n.lins[k]((a-b)**2).mean() for k,(a,b) in enumerate(zip(fa,fb))))
