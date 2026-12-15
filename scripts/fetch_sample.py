"""Download the verified development-only Allen file under an explicit cap."""
from pathlib import Path
import hashlib,json,urllib.request,time
ROOT=Path(__file__).resolve().parents[1]
URL='https://api.brain-map.org/api/v2/well_known_file_download/491201641'
EXPECTED_SIZE=97107384
EXPECTED_SHA256="c366e6450723018e09e457f70d85bae10f7751140c91ad29b1d801d9b40e2eb8"
if __name__=='__main__':
 p=ROOT/'data/dev_469803127.nwb';p.parent.mkdir(exist_ok=True)
 if p.exists():raise SystemExit('Refusing to replace an existing sample.')
 n=0;h=hashlib.sha256();start=time.perf_counter();tmp=p.with_suffix('.part')
 try:
  with urllib.request.urlopen(URL,timeout=30) as r,tmp.open('wb') as f:
   if int(r.headers.get('Content-Length','0'))!=EXPECTED_SIZE:raise ValueError('Remote size changed; reaudit first')
   while True:
    b=r.read(1024*1024)
    if not b:break
    n+=len(b)
    if n>100_000_000:raise ValueError('Sample cap exceeded')
    f.write(b);h.update(b)
  if n!=EXPECTED_SIZE:raise ValueError('Truncated sample')
  if h.hexdigest()!=EXPECTED_SHA256:raise ValueError('Remote content changed; reaudit first')
  tmp.replace(p)
  out={'url':URL,'specimen_id':469803127,'well_known_file_id':491201641,'bytes':n,'sha256':h.hexdigest(),'elapsed_seconds':round(time.perf_counter()-start,2),'purpose':'development-only raw recording inspection','checked_at':'2026-10-08'}
  (ROOT/'evidence/sample_download.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
 except Exception:
  if tmp.exists():tmp.unlink()
  raise
