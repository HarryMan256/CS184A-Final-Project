"""Download only the 50 public test images, labels and released winner masks.

HTTP byte ranges avoid downloading the hidden images and whole-slide images.
Each extracted member is validated by zipfile's CRC check.
"""
import concurrent.futures
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

URL='https://zenodo.org/records/10719375/files/Testing.zip?download=1'


class HTTPRangeFile(io.RawIOBase):
    def __init__(self,url,block=8*1024*1024):
        self.url=url; self.pos=0; self.block=block; self.cached_start=-1; self.cached=b''
        request=urllib.request.Request(url,headers={'Range':'bytes=-22'})
        with urllib.request.urlopen(request,timeout=60) as response:
            if response.status!=206: raise RuntimeError('Server does not honor byte ranges')
            self.size=int(response.headers['Content-Range'].split('/')[-1])
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else (self.pos+offset if whence==1 else self.size+offset)
        if self.pos<0: raise ValueError('Negative seek')
        return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0: return b''
        if not (self.cached_start<=self.pos and self.pos+n<=self.cached_start+len(self.cached)):
            start=(self.pos//self.block)*self.block
            end=min(self.size-1,max(start+self.block-1,self.pos+n-1))
            request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=120) as response:
                if response.status!=206: raise RuntimeError('Server ignored byte range')
                self.cached=response.read(); self.cached_start=start
            if len(self.cached)!=end-start+1: raise IOError('Incomplete range')
        offset=self.pos-self.cached_start; data=self.cached[offset:offset+n]; self.pos+=len(data)
        return data


def main():
    out=Path('public_test'); out.mkdir(exist_ok=True)
    reader=HTTPRangeFile(URL)
    with zipfile.ZipFile(reader) as archive:
        selected=[i for i in archive.infolist() if re.fullmatch(r'Testing/Public/(images|labels|1st_osilab_seg)/OpenTest_\d{3}(?:_label)?\.(?:png|bmp|tif|tiff)',i.filename)]
    selected.sort(key=lambda i:i.header_offset)
    groups=[selected[i:i+40] for i in range(0,len(selected),40)]
    def worker(items):
        with zipfile.ZipFile(HTTPRangeFile(URL)) as archive:
            for item in items:
                relative=Path(item.filename).relative_to('Testing/Public')
                dest=out/relative; dest.parent.mkdir(exist_ok=True)
                if not dest.exists(): dest.write_bytes(archive.read(item.filename))
                print('Downloaded',str(relative),flush=True)
    print('Selected',len(selected),'members; compressed MB',round(sum(i.compress_size for i in selected)/1e6),flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,groups))
    counts={name:len(list((out/name).glob('*'))) for name in ['images','labels','1st_osilab_seg']}
    assert counts=={'images':50,'labels':50,'1st_osilab_seg':50},counts
    manifest={'source':URL,'selection':'50 public OpenTest images; excludes WSI and hidden data','counts':counts,'crc_validation':'zipfile validates every extracted member'}
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile('public_test_data.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in out.rglob('*'):
            if path.is_file(): archive.write(path,path)
    print('PUBLIC TEST DOWNLOAD COMPLETE',counts,flush=True)


if __name__=='__main__': main()
