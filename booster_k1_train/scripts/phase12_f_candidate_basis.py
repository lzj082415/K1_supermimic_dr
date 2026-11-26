#!/usr/bin/env python3
"""Phase 12-F pure-PhysX audit of a low-dimensional correction basis."""
from __future__ import annotations
import argparse, importlib.util, json, math, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
D_SCRIPT=ROOT/'scripts/phase12_d_true_online_validation.py'
D_OUTPUT=ROOT/'outputs/phase12_d_true_online_v2'
GATE={
 'safe_bidirectional_span_min_m':0.020,
 'negative_authority_min_m':0.005,
 'positive_authority_min_m':0.005,
 'landing_rate_min':0.90,'stable_landing_rate_min':0.90,'fall_rate_max':0.05,
 'target_interval_m':[0.03,0.07],'endpoint_tolerance_m':0.005,
}

def load_module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
 assert s.loader is not None;sys.modules[name]=m;s.loader.exec_module(m);return m

def args():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output_dir',default=str(ROOT/'outputs/phase12_f_candidate_basis/smoke_1'))
 p.add_argument('--sources',type=int,default=1)
 p.add_argument('--run_audit',action='store_true')
 p.add_argument('--max_parallel',type=int,default=2)
 p.add_argument('--device',default='cuda:0')
 return p.parse_args()

def specs():
 rows=[{'name':'nominal','hip':0.,'knee':0.,'start':0,'duration':0,'family':'nominal'}]
 for group in ('hip','knee','hip_knee'):
  for alpha in (-.3,-.2,-.1,.1,.2,.3):
   rows.append({'name':f'{group}_a{alpha:+.1f}_s0_T10','hip':alpha if group!='knee' else 0.,
    'knee':alpha if group!='hip' else 0.,'start':0,'duration':10,'family':group})
 for alpha in (.2,.3):
  for sign in (-1,1):
   rows.append({'name':f'opposed_a{alpha:.1f}_{sign:+d}_s0_T10','hip':sign*alpha,
    'knee':-sign*alpha,'start':0,'duration':10,'family':'opposed'})
 # Strong timing variants; fixed s0/T10 variants above are not duplicated.
 for group in ('hip','hip_knee'):
  for alpha in (-.3,.3):
   for start,duration in ((0,5),(5,5),(5,10)):
    rows.append({'name':f'{group}_a{alpha:+.1f}_s{start}_T{duration}',
     'hip':alpha if group=='hip' else alpha,'knee':0. if group=='hip' else alpha,
     'start':start,'duration':duration,'family':f'{group}_timing'})
 assert len({r['name'] for r in rows})==len(rows)
 return rows

def ddir(source): return D_OUTPUT/'sources'/f"source_{source['index']:02d}_{source['uid'][:8]}"

def load_run(path): return torch.load(path,map_location='cpu',weights_only=False)['run']

def retry(d,*,output,retries=3,**kwargs):
 for i in range(retries):
  try:return d.run_worker(output=output,**kwargs)
  except RuntimeError:
   if output.is_file() or i+1>=retries:raise
   log=output.with_suffix('.log')
   if log.is_file():log.replace(output.with_suffix(f'.startup_failure_attempt{i+1}.log'))
   print(f'[phase12-f] native no-artifact retry {i+2}/{retries}: {output}',flush=True)
 raise AssertionError

def make_prefix(initial,nominal,spec,std,groups):
 if spec['family']=='nominal': return initial.clone()
 end=spec['start']+spec['duration']
 prefix=torch.cat([initial,nominal[:end].clone()],0)
 phase=torch.arange(1,spec['duration']+1,dtype=prefix.dtype)
 weights=torch.sin(torch.pi*phase/(spec['duration']+1))
 for group,key in (('hip_pitch','hip'),('knee_pitch','knee')):
  alpha=spec[key]
  if alpha:
   idx=groups[group]; segment=prefix[len(initial)+spec['start']:len(initial)+end]
   segment[:,idx]+=alpha*weights[:,None]*std[idx][None]
 return prefix

def process(source,cfg,d,std,output):
 source_out=output/f"source_{source['index']:02d}_{source['uid'][:8]}"; cached=ddir(source)
 init_sha=d.tensor_sha(source['initial_prefix'])
 plan_path=cached/f'plans/step07_initial_{init_sha[:16]}.pt'; plan=load_run(plan_path)
 nominal=plan['online_nominal_future_actions'].float()
 groups=d.resolve_joint_groups(list(plan['joint_names_runtime_order']))
 rows=[]
 for spec in specs():
  prefix=make_prefix(source['initial_prefix'],nominal,spec,std,groups)
  digest=d.tensor_sha(prefix)
  if spec['family']=='nominal':
   drow=next(x for sr in json.load(open(D_OUTPUT/'final_report.json'))['source_reports']
             if sr['source']['uid']==source['uid'] for x in sr['rows']
             if x['method']=='nominal' and abs(x['target']-.05)<1e-9)
   run=load_run(Path(drow['prefix_file']).parent.parent/'episodes'/f'final_{digest[:16]}.pt') if False else None
   # Execute/reuse an explicit nominal prefix for the same truth checks as all candidates.
  ppath=d.save_prefix(source_out/f'prefixes/{digest[:16]}.pt',prefix,
    {'phase':'12-F','source_uid':source['uid'],'spec':spec})
  opath=source_out/f'episodes/{digest[:16]}.pt'
  run=retry(d,mode='prefix_execute',output=opath,source=source,
            cfg=SimpleNamespace(horizon=20,device=cfg.device),prefix=ppath)
  exact=bool(run['action_prefix_exact'] and d.state_prefix_exact(plan,run,7))
  if not exact: raise RuntimeError(f"non-exact Phase12-F branch {source['uid']} {spec['name']}")
  o=run['outcome']; rows.append({**spec,'prefix_sha256':digest,'output':str(opath),
   'distance':float(o['forward_distance']),'takeoff':bool(o['takeoff_detected']),
   'landing':bool(o['landing_detected']),'stable':bool(o['stable_landing']),'fall':bool(o['fall'])})
 nominal_row=next(x for x in rows if x['family']=='nominal')
 safe=[x for x in rows if x['landing'] and x['stable'] and not x['fall']]
 distances=np.array([x['distance'] for x in safe])
 report={'source':{'index':source['index'],'uid':source['uid'],'seed':source['seed'],
   'initial_prefix_sha256':init_sha},'candidates':len(rows),'rows':rows,
   'all_prefix_and_state_replays_exact':True,
   'safe_range':{'min':float(distances.min()),'max':float(distances.max()),
    'span':float(distances.max()-distances.min()),'nominal':nominal_row['distance'],
    'negative_authority':float(nominal_row['distance']-distances.min()),
    'positive_authority':float(distances.max()-nominal_row['distance'])}}
 torch.save(report,source_out/'basis_results.pt')
 return report

def aggregate(results):
 rows=[x for r in results for x in r['rows']]; nominal={r['source']['uid']:r['safe_range']['nominal'] for r in results}
 safe=[x for x in rows if x['landing'] and x['stable'] and not x['fall']]
 spans=np.array([r['safe_range']['span'] for r in results])
 neg=np.array([r['safe_range']['negative_authority'] for r in results])
 pos=np.array([r['safe_range']['positive_authority'] for r in results])
 monotonic={}
 for family in ('hip','knee','hip_knee'):
  correlations=[]
  for result in results:
   selected=sorted([x for x in result['rows'] if x['family']==family],key=lambda x:x['hip']+x['knee'])
   axis=[x['hip']+x['knee'] for x in selected]; values=[x['distance'] for x in selected]
   correlations.append(float(spearmanr(axis,values).statistic))
  monotonic[family]={'spearman_mean':float(np.mean(correlations)),'per_source':correlations}
 coverage={'short_endpoint_reached':all(r['safe_range']['min']<=GATE['target_interval_m'][0]+GATE['endpoint_tolerance_m'] for r in results),
  'long_endpoint_reached':all(r['safe_range']['max']>=GATE['target_interval_m'][1]-GATE['endpoint_tolerance_m'] for r in results)}
 safety={'takeoff_rate':float(np.mean([x['takeoff'] for x in rows])),
  'landing_rate':float(np.mean([x['landing'] for x in rows])),
  'stable_rate':float(np.mean([x['stable'] for x in rows])),
  'fall_rate':float(np.mean([x['fall'] for x in rows]))}
 passed=bool(spans.mean()>=GATE['safe_bidirectional_span_min_m'] and neg.mean()>=GATE['negative_authority_min_m']
  and pos.mean()>=GATE['positive_authority_min_m'] and safety['landing_rate']>=GATE['landing_rate_min']
  and safety['stable_rate']>=GATE['stable_landing_rate_min'] and safety['fall_rate']<=GATE['fall_rate_max'])
 return {'phase':'12-F-candidate-action-basis-controllability-audit',
  'decision':'PASS' if passed and len(results)>=5 else 'FAIL' if len(results)>=5 else 'SMOKE_ONLY',
  'independent_source_contexts':len(results),'candidate_count_per_source':len(specs()),
  'gate':GATE,'truthfulness':{'all_prefix_and_state_replays_exact':all(r['all_prefix_and_state_replays_exact'] for r in results),
   'predictor_used':False,'mid_episode_restore_used':False},
  'safe_distance_range':{'span_mean':float(spans.mean()),'span_per_source':spans.tolist(),
   'negative_authority_mean':float(neg.mean()),'positive_authority_mean':float(pos.mean())},
  'target_coverage':coverage,'safety':safety,'monotonicity':monotonic,'source_reports':results}

def main():
 cfg=args()
 if cfg.sources>1 and not cfg.run_audit:raise SystemExit('--run_audit required beyond smoke')
 out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
 protocol={'gate':GATE,'specs':specs(),'sources':cfg.sources,'predictor_used':False}
 pp=out/'preregistered_protocol.json'
 normalized=json.loads(json.dumps(protocol))
 if pp.is_file() and json.load(open(pp))!=normalized:raise RuntimeError('preregistered protocol differs')
 pp.write_text(json.dumps(normalized,indent=2,sort_keys=True)+'\n')
 d=load_module('phase12_f_d',D_SCRIPT); sources=d.discover_sources(cfg.sources,7);std=d.action_std()
 results=[]
 with ThreadPoolExecutor(max_workers=min(cfg.max_parallel,len(sources))) as pool:
  fs={pool.submit(process,s,cfg,d,std,out/'sources'):s for s in sources}
  for f in as_completed(fs):
   result=f.result();results.append(result)
   (out/'interim_report.json').write_text(json.dumps(aggregate(results),indent=2,sort_keys=True,allow_nan=True)+'\n')
   print(f"[phase12-f] source={result['source']['uid']} complete",flush=True)
 report=aggregate(results);(out/'final_report.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=True)+'\n')
 print(json.dumps({k:report[k] for k in ('decision','independent_source_contexts','safe_distance_range','target_coverage','safety')},sort_keys=True))

if __name__=='__main__':main()
