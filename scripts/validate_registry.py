"""Validate syntax plus scientifically important referential/split integrity."""
from pathlib import Path
import json,sys
from jsonschema import Draft202012Validator,FormatChecker
ROOT=Path(__file__).resolve().parents[1]
def validate(root=ROOT):
    schema=json.loads((root/'registry/schema.json').read_text());Draft202012Validator.check_schema(schema)
    records={kind:json.loads((root/f'registry/{plural}.json').read_text()) for kind,plural in [('resource','resources'),('claim','claims'),('connection','connections')]}
    for kind,rows in records.items():
        validator=Draft202012Validator({'$schema':schema['$schema'],'$defs':schema['$defs'],'$ref':f'#/$defs/{kind}'},format_checker=FormatChecker())
        for row in rows:validator.validate(row)
        ids=[r['id'] for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError(f'Duplicate {kind} IDs')
    resource_ids={r['id'] for r in records['resource']};claim_ids={r['id'] for r in records['claim']}
    for r in records['resource']:
        if not set(r['claim_ids'])<=claim_ids:raise ValueError('Unresolved resource claim')
        for path in r.get('evidence_paths',[]):
            if not (root/'evidence'/path).is_file():raise ValueError(f'Missing evidence {path}')
    for e in records['connection']:
        if not set(e['source_resource_ids']+e['target_resource_ids'])<=resource_ids:raise ValueError('Unresolved edge endpoint')
        if not set(e['evidence_claim_ids'])<=claim_ids:raise ValueError('Unresolved edge evidence')
        if e['support']=='direct' and not e['evidence_claim_ids']:raise ValueError('Direct edge has no evidence')
    split=json.loads((root/'experiments/E0_cell_prior_transfer/split_manifest.json').read_text())
    used=set();cells=set()
    for name,rows in split['groups'].items():
        donors={r['donor_id'] for r in rows}
        if used&donors:raise ValueError('Donor leakage across groups')
        used|=donors
        for r in rows:
            if r['specimen_id'] in cells or r['specimen_id'] in split['adapter_only_specimens']:raise ValueError('Specimen leakage')
            cells.add(r['specimen_id'])
            if set(r['calibration_sweeps'])&set(r['prediction_sweeps']):raise ValueError('Sweep leakage')
    return {'resources':len(resource_ids),'claims':len(claim_ids),'connections':len(records['connection']),'distinct_cohort_donors':len(used),'status':'passed; scientific claims not experimentally established'}
if __name__=='__main__':print(json.dumps(validate(),indent=2))
