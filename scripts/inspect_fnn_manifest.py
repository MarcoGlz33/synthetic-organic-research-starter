"""Inspect a remote ZIP central directory and CSV metadata; never load weights."""
import io,json,urllib.request,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL='https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/foundation_model/foundational_model_weights_and_metadata_v1.zip'
class RangeFile(io.RawIOBase):
 def __init__(self,url,size,cap=10_000_000): self.url=url;self.size=size;self.pos=0;self.bytes=0;self.cap=cap
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  if self.pos<0:raise ValueError('negative seek')
  return self.pos
 def read(self,n=-1):
  n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
  if n<=0:return b''
  if self.bytes+n>self.cap:raise ValueError('Range-read budget exceeded')
  start=self.pos;end=start+n-1
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
  with urllib.request.urlopen(req,timeout=30) as r:
   if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):raise ValueError('Server did not honor exact Range')
   b=r.read(n+1)
  self.bytes+=len(b)
  if len(b)!=n:raise ValueError('Unexpected range length')
  self.pos+=n;return b
if __name__=='__main__':
 rf=RangeFile(URL,222243698)
 with zipfile.ZipFile(rf) as z:
  members=[{'name':i.filename,'uncompressed_bytes':i.file_size,'compressed_bytes':i.compress_size,'crc32':i.CRC} for i in z.infolist()]
  for name in ['scans.csv','units.csv']:
   info=z.getinfo(name)
   if info.file_size>10_000_000:continue
   b=z.read(name);(ROOT/'evidence'/('fnn_'+name)).write_bytes(b)
  out={'url':URL,'archive_size_bytes':rf.size,'transferred_bytes':rf.bytes,'members':members,'full_archive_hash_verified':False,'checked_at':'2026-10-08'}
  (ROOT/'evidence/fnn_zip_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
  print('ZIP_MEMBERS',len(members),'TRANSFERRED',rf.bytes)
  print((ROOT/'evidence/fnn_scans.csv').read_text()[:1200])
