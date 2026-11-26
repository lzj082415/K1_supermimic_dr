#!/usr/bin/env python3
"""Phase 12-F.2 compact hip-dominant timing controllability audit."""
from __future__ import annotations
import argparse, importlib.util, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
F_PATH=ROOT/"scripts/phase12_f_candidate_basis.py"
F1_PATH=ROOT/"scripts/phase12_f1_safe_long_boundary.py"
D_PATH=ROOT/"scripts/phase12_d_true_online_validation.py"
GATE={"distance_min_m":.065,"preferred_distance_m":.070,"landing_rate_min":.99,
 "stable_landing_rate_min":.95,"fall_rate_max":.05,"required_sources":5}

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
 assert s.loader is not None;sys.modules[name]=m;s.loader.exec_module(m);return m

def specs():
 rows=[]
 for hip in (.3,.4,.5):
  for start in (0,2,5):
   for duration in (5,10):
    rows.append({"name":f"hip{hip:+.2f}_knee+0.05_s{start}_T{duration}",
     "hip":hip,"knee":.05,"start":start,"duration":duration,"family":"coarse"})
 for knee in (0.,.05,.10):
  rows.append({"name":f"hip+0.40_knee{knee:+.2f}_s2_T7",
   "hip":.4,"knee":knee,"start":2,"duration":7,"family":"knee_probe"})
 rows[0]["family"]="nominal"
 assert len(rows)==21 and len({x["name"] for x in rows})==21
 return rows

def rates(rows):
 return {"takeoff_rate":float(np.mean([x["takeoff"] for x in rows])),
  "landing_rate":float(np.mean([x["landing"] for x in rows])),
  "stable_landing_rate":float(np.mean([x["stable"] for x in rows])),
  "fall_rate":float(np.mean([x["fall"] for x in rows]))}

def safe(m):
 return m["landing_rate"]>=.99 and m["stable_landing_rate"]>=.95 and m["fall_rate"]<=.05

def enrich(report):
 for row in report["rows"]:
  run=torch.load(row["output"],map_location="cpu",weights_only=False)["run"];o=run["outcome"]
  row["distance_m"]=row.pop("distance")
  row["root_height_after_landing_m"]=float(o.get("root_height_after_landing",float("nan")))
  row["landing_orientation_error_rad"]=float(o.get("landing_orientation_error",float("nan")))
  row["recovery_steps"]=int(o.get("recovery_steps",-1))
  row["final_root_height_m"]=float(run["trajectory"]["root_pos"][-1,2])
  row["final_root_speed_mps"]=float(torch.linalg.vector_norm(run["trajectory"]["root_vel"][-1,:3]))
 return report

def aggregate(results):
 names=[x["name"] for x in specs()];fixed=[]
 for name in names:
  rows=[next(x for x in r["rows"] if x["name"]==name) for r in results]
  m=rates(rows);ds=np.array([x["distance_m"] for x in rows]);spec=rows[0]
  fixed.append({"name":name,"hip":spec["hip"],"knee":spec["knee"],"start":spec["start"],
   "duration":spec["duration"],"n":len(rows),"distance_mean_m":float(ds.mean()),
   "distance_min_m":float(ds.min()),"distance_max_m":float(ds.max()),
   "distance_ge65_rate":float(np.mean(ds>=.065)),"distance_ge70_rate":float(np.mean(ds>=.070)),
   "safety":m,"gate_pass":bool(len(results)==5 and ds.min()>=.065 and safe(m))})
 chosen=[]
 for r in results:
  valid=[x for x in r["rows"] if x["landing"] and x["stable"] and not x["fall"]]
  chosen.append(max(valid,key=lambda x:x["distance_m"]))
 m=rates(chosen);ds=np.array([x["distance_m"] for x in chosen])
 state_pass=bool(len(results)==5 and np.all(ds>=.065) and safe(m))
 allrows=[x for r in results for x in r["rows"]]
 decision="PASS" if any(x["gate_pass"] for x in fixed) or state_pass else ("FAIL" if len(results)==5 else "IN_PROGRESS")
 factor={}
 for key in ("hip","start","duration","knee"):
  factor[key]=[]
  for value in sorted({x[key] for x in allrows}):
   subset=[x for x in allrows if x[key]==value]
   factor[key].append({"value":value,"n":len(subset),
    "distance_mean_m":float(np.mean([x["distance_m"] for x in subset])),"safety":rates(subset)})
 return {"phase":"12-F.2-hip-dominant-timing-coarse-audit","decision":decision,"gate":GATE,
  "protocol":{"design":"compact_coarse_plus_knee_probe","candidate_count":21,
   "predictor_used":False,"ppo_modified":False,"mid_episode_restore_used":False},
  "independent_source_contexts":len(results),
  "truthfulness":{"all_prefix_and_state_replays_exact":all(r["all_prefix_and_state_replays_exact"] for r in results)},
  "overall_safety":rates(allrows),"fixed_candidate_analysis":fixed,"factor_summary":factor,
  "state_dependent_safe_frontier":{"selected":[{"source_uid":r["source"]["uid"],
   "name":x["name"],"distance_m":x["distance_m"]} for r,x in zip(results,chosen)],
   "distance_mean_m":float(ds.mean()),"distance_min_m":float(ds.min()),
   "distance_max_m":float(ds.max()),"distance_ge65_rate":float(np.mean(ds>=.065)),
   "distance_ge70_rate":float(np.mean(ds>=.070)),"safety":m,"gate_pass":state_pass},
  "source_reports":results}

def main():
 p=argparse.ArgumentParser();p.add_argument("--output_dir",default=str(ROOT/"outputs/phase12_f2_hip_timing/coarse_5"))
 p.add_argument("--sources",type=int,default=1);p.add_argument("--run_audit",action="store_true")
 p.add_argument("--max_parallel",type=int,default=2);p.add_argument("--device",default="cuda:0");cfg=p.parse_args()
 if cfg.sources not in (1,5) or (cfg.sources==5 and not cfg.run_audit):raise SystemExit("use --sources 1 or --sources 5 --run_audit")
 out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
 protocol={"phase":"12-F.2","stage":"coarse","gate":GATE,"sources":cfg.sources,"specs":specs()}
 pp=out/"preregistered_protocol.json"
 if pp.is_file() and json.load(open(pp))!=protocol:raise RuntimeError("protocol differs")
 pp.write_text(json.dumps(protocol,indent=2,sort_keys=True)+"\n")
 d=module("f2_d",D_PATH);f=module("f2_f",F_PATH);f.specs=specs
 original=f.make_prefix
 def make_prefix(initial,nominal,spec,std,groups):
  actual=dict(spec);actual["family"]="f2_candidate"
  return original(initial,nominal,actual,std,groups)
 f.make_prefix=make_prefix;sources=d.discover_sources(cfg.sources,7);std=d.action_std();results=[]
 with ThreadPoolExecutor(max_workers=min(cfg.max_parallel,len(sources))) as pool:
  futures=[pool.submit(f.process,s,cfg,d,std,out/"sources") for s in sources]
  for future in as_completed(futures):
   r=enrich(future.result());results.append(r);results.sort(key=lambda x:x["source"]["index"])
   (out/"interim_report.json").write_text(json.dumps(aggregate(results),indent=2,sort_keys=True,allow_nan=True)+"\n")
   print(f"[phase12-f2] source={r['source']['uid']} complete",flush=True)
 report=aggregate(results);(out/"final_report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=True)+"\n")
 print(json.dumps({"decision":report["decision"],"sources":len(results),
  "overall_safety":report["overall_safety"],"frontier":report["state_dependent_safe_frontier"]},sort_keys=True))
if __name__=="__main__":main()
