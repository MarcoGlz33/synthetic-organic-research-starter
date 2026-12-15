"""Fetch one previously inspected, omitted public source with strict byte/hash limits.
Does not execute downloaded code. Does not reconstitute members of a remote ZIP.
"""
from pathlib import Path
from urllib.request import Request,urlopen
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('id');args=p.parse_args()
 rows=json.loads((ROOT/'evidence/source_manifest.json').read_text())
 matches=[r for r in rows if r['id']==args.id and r.get('status')=='downloaded']
 if len(matches)!=1:raise SystemExit('Expected one successfully inspected standalone source ID.')
 r=matches[0];out=(ROOT/r['path']).resolve()
 if not out.is_relative_to(ROOT/'evidence'):raise SystemExit('Invalid output path')
 if out.exists():raise SystemExit('Refusing to overwrite evidence.')
 size=r['bytes']
 if size>5_000_000:raise SystemExit('Source exceeds this helper cap.')
 with urlopen(Request(r['url'],headers={'User-Agent':'ResearchEvidenceAudit/0.1'}),timeout=30) as response:
  data=response.read(size+1)
 if len(data)!=size or hashlib.sha256(data).hexdigest()!=r['sha256']:
  raise SystemExit('Source changed; preserve original manifest and create a new dated audit.')
 out.write_bytes(data)
 print(json.dumps({'path':r['path'],'bytes':len(data),'sha256':r['sha256'],'note':'Add these bytes to the cumulative download ledger; no code executed.'}))
