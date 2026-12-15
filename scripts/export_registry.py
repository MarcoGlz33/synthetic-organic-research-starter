"""Render the checked registry as a readable Markdown catalog; no network."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def escape(value):return str(value).replace('|','\\|').replace('\n',' ')
if __name__=='__main__':
 rows=json.loads((ROOT/'registry/resources.json').read_text())
 lines=['# Resource catalog','', 'Generated from `registry/resources.json`. Verification depth describes a completed action, not a capability claim.','', '| ID / resource | Checked depth | Contribution | Limitation |','|---|---|---|---|']
 for r in rows:lines.append(f"| `{r['id']}` / [{escape(r['name'])}]({r['official_url']}) | {escape(r['verification_depth'])} | {escape(r['contribution'])} | {escape(r['limitations'])} |")
 out=ROOT/'docs/resource_catalog.md';out.write_text('\n'.join(lines)+'\n');print(out)
