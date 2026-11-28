"""Targeted, geographically separated FLAIR RGB/mask preparation and refinement."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import shutil
import struct
import threading
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
import train as t

REPO = 'IGNF/FLAIR-1-2'
REVISION = '4e2508962a3316f348a32ee1ae865ecb0212df03'
ROOT = t.DATA / 'flair'
POLICY = 'flair-rgb-six-v1'
DOMAINS = {'train': [('train-val','D013_2020'),('train-val','D034_2021'),('train-val','D033_2021')],
           'val': [('train-val','D066_2021'),('train-val','D029_2021')],
           'test': [('flair#2-test','D064_2021'),('flair#1-test','D083_2020')]}
# Source physical-cover labels with no unambiguous requested heading stay ignored.
# In particular, plowed fields are Agriculture, never Bare ground.
LUT = np.array([255,2,255,255,5,1,4,4,255,0,0,0,0,1,255,255,255,255,255,255],dtype='uint8')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def labels(mask):
    mask=np.asarray(mask)
    if mask.ndim!=2 or not np.issubdtype(mask.dtype,np.integer) or not set(np.unique(mask))<=set(range(20)):
        raise ValueError('Expected a single-channel FLAIR mask with source IDs 0-19')
    return LUT[mask].astype('int64')


class RemoteZip(io.RawIOBase):
    """Read only required ZIP ranges; refuse servers that return a whole archive."""
    def __init__(self,url,size):
        self.url,self.size,self.position=url,size,0
        self.bytes_received=0;self.cached=None
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=position<=self.size:raise ValueError('Invalid ZIP seek')
        self.position=position;return position
    def fetch(self,start,length):
        import requests
        if not 0<=start<self.size or not 0<length<=64*1024*1024 or start+length>self.size:
            raise ValueError('Invalid or excessive archive range')
        if self.cached is not None:
            offset,data=self.cached
            if offset<=start and start+length<=offset+len(data):return data[start-offset:start-offset+length]
        end=start+length-1
        for attempt in range(3):
            try:
                with requests.get(self.url+f'?download=true&part={start}-{length}',headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise ValueError('Server did not honor the requested archive range')
                    data=response.raw.read(length+1)
                    if len(data)!=length:raise ValueError('Truncated archive range')
                    self.bytes_received+=len(data);return data
            except (requests.RequestException,ValueError):
                if attempt==2:raise
                time.sleep(2*(attempt+1))
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.position,self.size-self.position)
        if n==0:return b''
        data=self.fetch(self.position,n);self.position+=len(data);return data
    def member(self,info):
        if info.flag_bits&1 or info.compress_type not in (0,8) or not 0<info.file_size<=16*1024*1024:
            raise ValueError('Unsupported or oversized ZIP member')
        length=min(self.size-info.header_offset,30+len(info.filename.encode())+len(info.extra)+info.compress_size+4096)
        block=self.fetch(info.header_offset,length)
        if block[:4]!=b'PK\x03\x04':raise ValueError('Invalid local ZIP header')
        name_length,extra_length=struct.unpack_from('<HH',block,26)
        start=30+name_length+extra_length
        name=block[30:30+name_length].decode('utf-8' if info.flag_bits&2048 else 'cp437')
        if name!=info.filename or start+info.compress_size>len(block):raise ValueError('ZIP member header mismatch')
        compressed=block[start:start+info.compress_size]
        if info.compress_type==8:
            decoder=zlib.decompressobj(-15);data=decoder.decompress(compressed,info.file_size+1)
            if not decoder.eof:raise ValueError('Invalid compressed ZIP member')
        else:data=compressed
        if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise ValueError('ZIP member checksum mismatch')
        return data


def select_rows(rows,count,seed=42):
    rng=random.Random(seed);selected=[]
    for target in [4,12,5,11]:
        pool=[r for r in rows if r['counts'][target]>=.05*512*512 and r['id'] not in {s['id'] for s in selected}]
        selected+=rng.sample(pool,min(count//4,len(pool)))
    remaining=[r for r in rows if r['id'] not in {s['id'] for s in selected}]
    selected+=rng.sample(remaining,min(count-len(selected),len(remaining)))
    return selected


def load_manifest(expected=None,verify_files=False):
    value=json.loads((ROOT/'manifest.json').read_text());fingerprint=value.pop('fingerprint')
    if digest(value)!=fingerprint or (expected and expected!=fingerprint) or value['revision']!=REVISION or value['policy']!=POLICY:
        raise ValueError('FLAIR snapshot or mapping changed')
    seen=set();domains={fold:set() for fold in DOMAINS}
    for row in value['records']:
        if (row['source_split'],row['domain']) not in DOMAINS[row['fold']]:raise ValueError('FLAIR geographic fold mismatch')
        if row['pixel_fingerprint'] in seen:raise ValueError('Duplicate FLAIR image across selected records')
        seen.add(row['pixel_fingerprint']);domains[row['fold']].add(row['domain'])
        if verify_files:
            for key in ['image','mask']:
                path=ROOT/row[key]
                if hashlib.sha256(path.read_bytes()).hexdigest()!=row[key+'_sha256']:raise ValueError('FLAIR file changed: '+str(path))
    if any(domains[a]&domains[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise ValueError('FLAIR domains cross folds')
    return dict(value,fingerprint=fingerprint)


def prepare(train_per_domain=256,evaluation_per_domain=128,workers=4):
    import requests
    import tifffile
    from urllib.parse import quote
    if min(train_per_domain,evaluation_per_domain,workers)<1:raise ValueError('Positive sample counts and workers required')
    ROOT.mkdir(parents=True,exist_ok=True)
    config={'train_per_domain':train_per_domain,'evaluation_per_domain':evaluation_per_domain,'seed':42}
    if (ROOT/'manifest.json').exists():
        state=load_manifest(verify_files=True)
        if state['sampling']!=config:raise ValueError('Existing FLAIR snapshot has a different sample configuration')
        print('FLAIR_CACHE_VERIFIED',len(state['records']),flush=True);return state
    if shutil.disk_usage(ROOT).free<4*1024**3:raise RuntimeError('Keep at least 4 GiB free before preparing FLAIR')
    base=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/'
    tree=requests.get(f'https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}?recursive=true&limit=1000',timeout=45);tree.raise_for_status()
    sizes={row['path']:row['size'] for row in tree.json() if row['type']=='file'}
    metadata_path=ROOT/'source-metadata.json'
    if not metadata_path.exists():
        response=requests.get(base+'aux-data/flair_aerial_metadata.json',timeout=90);response.raise_for_status();metadata_path.write_bytes(response.content)
    metadata=json.loads(metadata_path.read_text());records=[];network_bytes=0
    journal=ROOT/'prepared.jsonl';previous={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                row=json.loads(line);previous[row['id']]=row
            except json.JSONDecodeError:raise ValueError('Incomplete FLAIR journal; review before resuming')
    protection=json.loads((t.DATA/'evaluation/protection.json').read_text());stored=protection.pop('fingerprint')
    if digest(protection)!=stored:raise ValueError('Evaluation protection changed')
    protected=set(protection['pixel_fingerprints']);lock=threading.Lock()
    for fold,domains in DOMAINS.items():
        for split,domain in domains:
            source_path=f'data/{split}/{domain}.zip';reader=RemoteZip(base+quote(source_path,safe='/'),sizes[source_path])
            with zipfile.ZipFile(reader) as archive:infos={info.filename:info for info in archive.infolist()}
            masks=[info for name,info in infos.items() if name.startswith('labels/') and name.endswith('.tif')]
            if not masks:raise ValueError('Missing source masks: '+domain)
            start=min(info.header_offset for info in masks);last=max(masks,key=lambda info:info.header_offset)
            length=min(reader.size-start,last.header_offset-start+last.compress_size+8192)
            reader.cached=(start,reader.fetch(start,length))
            scanned=[]
            for info in masks:
                raw=reader.member(info);mask=tifffile.imread(io.BytesIO(raw));labels(mask)
                ident=Path(info.filename).stem.replace('MSK_','IMG_');meta=metadata[ident]
                if meta['domain']!=domain:raise ValueError('Image metadata domain mismatch')
                scanned.append({'id':ident,'mask_member':info.filename,'image_member':info.filename.replace('labels/','aerial/').replace('MSK_','IMG_'),
                    'counts':np.bincount(mask.ravel(),minlength=20).tolist(),'source_mask_sha256':hashlib.sha256(raw).hexdigest(),
                    'fold':fold,'source_split':split,'domain':domain,'metadata':meta})
            selected=select_rows(scanned,train_per_domain if fold=='train' else evaluation_per_domain)
            (ROOT/(domain+'-mask-index.json')).write_text(json.dumps(scanned))
            def save(row):
                if row['id'] in previous:
                    cached=previous[row['id']]
                    if cached['domain']!=domain or cached['fold']!=fold:raise ValueError('Resume fold mismatch')
                    for key in ['image','mask']:
                        if hashlib.sha256((ROOT/cached[key]).read_bytes()).hexdigest()!=cached[key+'_sha256']:raise ValueError('Resume file changed')
                    return cached
                if shutil.disk_usage(ROOT).free<3*1024**3:raise RuntimeError('FLAIR preparation stopped to retain disk space')
                raw=reader.member(infos[row['image_member']]);array=tifffile.imread(io.BytesIO(raw))
                if array.shape!=(512,512,5) or array.dtype!=np.uint8:raise ValueError('Expected native 512x512 uint8 five-band FLAIR image')
                rgb=Image.fromarray(array[...,:3]);fingerprint=t.pixel_fingerprint(rgb)
                if fingerprint in protected:raise ValueError('Protected user/reference image entered FLAIR')
                source_mask=reader.member(infos[row['mask_member']])
                if hashlib.sha256(source_mask).hexdigest()!=row['source_mask_sha256']:raise ValueError('Source mask changed during preparation')
                mask=Image.fromarray(tifffile.imread(io.BytesIO(source_mask)))
                record=dict(row,pixel_fingerprint=fingerprint,source_image_sha256=hashlib.sha256(raw).hexdigest())
                for key,image in [('image',rgb),('mask',mask)]:
                    relative=key+'s/'+row['id']+'.png';path=ROOT/relative;path.parent.mkdir(exist_ok=True)
                    temporary=path.with_suffix('.tmp');image.save(temporary,format='PNG');temporary.replace(path)
                    record[key]=relative;record[key+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                with lock:
                    with journal.open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
                return record
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers,8)) as executor:
                records+=list(executor.map(save,selected))
            network_bytes+=reader.bytes_received
            print('FLAIR_DOMAIN_READY',fold,domain,len(selected),'total',len(records),flush=True)
    state={'repo':REPO,'revision':REVISION,'policy':POLICY,'license':'Etalab Open Licence 2.0','ground_resolution_m':.2,
        'bands_retained':['Red','Green','Blue'],'source_metadata_sha256':hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        'sampling':config,'network_bytes_this_attempt':network_bytes,'records':records,
        'limitations':'Targeted class-enriched subset, not representative of France. Official domains separate folds; cross-dataset geographic overlap remains to be audited. Ambiguous source labels ignored, no new prediction category.'}
    state['fingerprint']=digest(state);temporary=ROOT/'manifest.tmp';temporary.write_text(json.dumps(state,indent=2));temporary.replace(ROOT/'manifest.json')
    load_manifest(verify_files=True)
    print('FLAIR_PREPARATION_COMPLETE',len(records),state['fingerprint'],flush=True);return state


class FlairData(torch.utils.data.Dataset):
    def __init__(self,rows,training=False):self.rows,self.training=rows,training
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(ROOT/row['image']) as image,Image.open(ROOT/row['mask']) as mask:
            image=image.convert('RGB');target=Image.fromarray(labels(np.asarray(mask)).astype('uint8'))
        if self.training:
            if random.random()<.5:
                side=random.choice([128,192,256,384]);image=image.resize((side,side),Image.Resampling.BILINEAR).resize((512,512),Image.Resampling.BILINEAR)
            if random.random()<.5:image,target=TF.hflip(image),TF.hflip(target)
            if random.random()<.5:image,target=TF.vflip(image),TF.vflip(target)
            turns=random.randint(0,3)
            image,target=image.rotate(90*turns),target.rotate(90*turns)
            image=transforms.ColorJitter(.08,.08,.05,.005)(image)
        return TF.normalize(TF.to_tensor(image),t.MEAN,t.STD),torch.from_numpy(np.asarray(target,dtype='int64').copy())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare'])
    parser.add_argument('--train-per-domain',type=int,default=256);parser.add_argument('--evaluation-per-domain',type=int,default=128)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    prepare(args.train_per_domain,args.evaluation_per_domain,args.workers)
