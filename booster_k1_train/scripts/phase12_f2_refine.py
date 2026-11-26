#!/usr/bin/env python3
"""Phase 12-F.2 five-source local refinement of the promising long-end region."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
F_PATH=ROOT/"scripts/phase12_f_candidate_basis.py"
F2_PATH=ROOT/"scripts/phase12_f2_hip_timing.py"
D_PATH=ROOT/"scripts/phase12_d_true_online_validation.py"

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
 assert s.loader is not None;sys.modules[name]=m;s.loader.exec_module(m);return m

def specs():
 rows=[]
 for hip in (.4,.5):
  for knee in (0.,.05,.10):
   rows.append({"name":f"hip{hip:+.2f}_knee{knee:+.2f}_s5_T10","hip":hip,
    "knee":knee,"start":5,"duration":10,"family":"refine"})
 rows[0]["family"]="nominal"
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument("--output_dir",default=str(ROOT/"outputs/phase12_f2_hip_timing/refine_5"))
 p.add_argument("--sources",type=int,default=5);p.add_argument("--run_audit",action="store_true")
 p.add_argument("--max_parallel",type=int,default=2);p.add_argument("--device",default="cuda:0");cfg=p.parse_args()
 if cfg.sources!=5 or not cfg.run_audit:raise SystemExit("refinement requires --sources 5 --run_audit")
 out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
 f2=module("f2r_core",F2_PATH);d=module("f2r_d",D_PATH);f=module("f2r_f",F_PATH)
 f2.specs=specs;f.specs=specs
 protocol={"phase":"12-F.2","stage":"local_refinement","gate":f2.GATE,
  "sources":5,"specs":specs()}
 pp=out/"preregistered_protocol.json"
 if pp.is_file() and json.load(open(pp))!=protocol:raise RuntimeError("protocol differs")
 pp.write_text(json.dumps(protocol,indent=2,sort_keys=True)+"\n")
 original=f.make_prefix
 def make_prefix(initial,nominal,spec,std,groups):
  actual=dict(spec);actual["family"]="f2_refine"
  return original(initial,nominal,actual,std,groups)
 f.make_prefix=make_prefix;sources=d.discover_sources(5,7);std=d.action_std();results=[]
 with ThreadPoolExecutor(max_workers=min(cfg.max_parallel,len(sources))) as pool:
  futures=[pool.submit(f.process,s,cfg,d,std,out/"sources") for s in sources]
  for future in as_completed(futures):
   r=f2.enrich(future.result());results.append(r);results.sort(key=lambda x:x["source"]["index"])
   report=f2.aggregate(results)
   (out/"interim_report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=True)+"\n")
   print(f"[phase12-f2-refine] source={r['source']['uid']} complete",flush=True)
 report=f2.aggregate(results)
 (out/"final_report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=True)+"\n")
 print(json.dumps({"decision":report["decision"],"sources":len(results),
  "overall_safety":report["overall_safety"],"frontier":report["state_dependent_safe_frontier"]},sort_keys=True))
if __name__=="__main__":main()
