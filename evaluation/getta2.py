import sys,os,zipfile,requests,time
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
N=40
def one(a):
    env,part=a; out=f'data/ta/{env}/{part}'; os.makedirs(out,exist_ok=True)
    if len(os.listdir(out))==N and os.path.exists(f'{out}/.ok'): return
    base=f'https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/main/{env}/Easy/{part}.zip'
    r=requests.head(base,allow_redirects=False,timeout=30)
    if r.status_code!=302: return print(a,r.status_code,r.headers.get('Retry-After'),flush=True)
    u=r.headers['Location']
    with RemoteZip(u) as z:
        I=sorted([i for i in z.infolist() if i.filename.endswith(('.png','.npy'))],key=lambda i:i.filename)
        tr=sorted({i.filename.split('/')[-3] for i in I}); t=tr[len(tr)//2]
        f=[i for i in I if i.filename.split('/')[-3]==t]; s=len(f)//2; f=f[s:s+N]
        lo=min(i.header_offset for i in f); hi=max(i.header_offset+i.compress_size+400 for i in f)
        blob=None
        if hi-lo<4*sum(i.compress_size for i in f): 
            blob=requests.get(u,headers={'Range':f'bytes={lo}-{hi}'},timeout=200).content
        import struct,zlib
        for k,i in enumerate(f):
            if blob is not None:
                p=i.header_offset-lo; a1,b1=struct.unpack('<HH',blob[p+26:p+30]); d=blob[p+30+a1+b1:p+30+a1+b1+i.compress_size]
                if i.compress_type==8: d=zlib.decompress(d,-15)
                assert zlib.crc32(d)==i.CRC
            else: d=z.read(i)
            open(f'{out}/{k:04d}{i.filename[-4:]}','wb').write(d)
        open(f'{out}/.ok','w').write(f'{env}/Easy/{t} {f[0].filename} {f[-1].filename}')
    print(a,t,s,'blob' if blob else 'each',flush=True)
def safe(a):
    try: one(a)
    except Exception as e: print(a,repr(e)[:150],flush=True)
jobs=[('soulcity','image_left')]
with ThreadPoolExecutor(4) as ex: list(ex.map(safe,jobs))
