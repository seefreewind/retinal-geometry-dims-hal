"""Verify archived public files and source counts without rerunning simulations."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 manifest=json.loads((ROOT/'provenance/release_manifest.json').read_text())
 for item in manifest['files']:
  p=ROOT/item['path']
  if not p.is_file() or sha(p)!=item['sha256']:raise RuntimeError('Release file changed or missing: '+item['path'])
 counts={}
 for n,expected in [('step3_cohort_params.csv',300),('step3_cohort_optical_results.csv',5580),('step3_sobol_evaluations.csv',4608),('step3b_sobol_regime_outputs.csv',4608)]:
  with (ROOT/'outputs'/n).open() as f:counts[n]=sum(1 for _ in csv.DictReader(f))
  if counts[n]!=expected:raise RuntimeError(f'{n}: expected {expected}, got {counts[n]}')
 with (ROOT/'outputs/step3_cohort_optical_results.csv').open() as f: optical=list(csv.DictReader(f))
 layouts={k:sum(r['layout']==k for r in optical) for k in ['default','literal']}
 assert layouts=={'default':5400,'literal':180},layouts
 counts['cohort_records_by_layout']=layouts
 print(json.dumps({'files_verified':len(manifest['files']),'counts':counts,'new_simulations_performed':False},indent=2))
if __name__=='__main__':verify()
