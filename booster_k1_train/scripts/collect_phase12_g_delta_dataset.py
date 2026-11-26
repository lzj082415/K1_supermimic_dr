#!/usr/bin/env python3
"""Collect Phase 12-G state-dependent low-dimensional delta-outcome branches."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/"outputs/phase11_2_final_500/final_snapshot_manifest.json"
D_PATH=ROOT/"scripts/phase12_d_true_online_validation.py"
F_PATH=ROOT/"scripts/phase12_f_candidate_basis.py"
PYTHON=Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
WORKER=ROOT/"scripts/process_isolated_replay_worker.py"

def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s)
 assert s.loader is not None;sys.modules[name]=m;s.loader.exec_module(m);return m

def candidates():
 rows=[{"name":"nominal","hip":0.,"knee":0.,"start":0,"duration":0,"family":"nominal"}]
 for hip in (-.3,-.2,-.1,.1,.2,.3,.35,.4,.45,.48,.5,.51,.52,.53):
  rows.append({"name":f"hip{hip:+.2f}_knee+0.00_s5_T10","hip":hip,"knee":0.,
   "start":5,"duration":10,"family":"hip_sweep"})
 for hip in (.4,.5,.52):
  for knee in (.05,.1):
   rows.append({"name":f"hip{hip:+.2f}_knee{knee:+.2f}_s5_T10","hip":hip,"knee":knee,
    "start":5,"duration":10,"family":"boundary"})
 for start,duration in ((0,5),(2,7),(2,10),(5,5)):
  rows.append({"name":f"hip+0.40_knee+0.05_s{start}_T{duration}","hip":.4,"knee":.05,
   "start":start,"duration":duration,"family":"timing"})
 for knee in (-.3,-.1):
  rows.append({"name":f"hip+0.00_knee{knee:+.2f}_s5_T10","hip":0.,"knee":knee,
   "start":5,"duration":10,"family":"short_knee"})
 assert len(rows)==27 and len({x["name"] for x in rows})==27
 return rows

def file_sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
 return h.hexdigest()

def load_sources(limit,offset):
 manifest=json.load(open(SNAPSHOT));entries=manifest["sources"][offset:offset+limit];result=[]
 for i,e in enumerate(entries,offset):
  parent=Path(e["paired_dataset"]).parent
  dirs=list(parent.glob("source_seed_*"))
  if len(dirs)!=1:raise RuntimeError(f"ambiguous source dir {parent}")
  sd=dirs[0];pair=torch.load(e["paired_dataset"],map_location="cpu",weights_only=False)
  row=pair["samples"][0];baseline_path=sd/"baseline.pt";ic=sd/"initial_condition.pt"
  baseline=torch.load(baseline_path,map_location="cpu",weights_only=False)["run"]
  anchor=int(row["intervention_step"]);prefix=baseline["executed_actions"][:anchor].float().contiguous()
  future=row["nominal_future_actions"].float().contiguous()
  if prefix.shape!=(anchor,22) or future.shape!=(20,22) or row["context_state_history"][-1].shape!=(59,):
   raise RuntimeError(f"invalid tensors {e['source_uid']}")
  result.append({"index":i,"uid":e["source_uid"],"split_group_uid":e["split_group_uid"],
   "seed":int(e["spec"]["seed"]),"task":e["spec"]["task"],"checkpoint":Path(e["spec"]["checkpoint"]),
   "ic":ic,"baseline_path":baseline_path,"baseline":baseline,"anchor":anchor,
   "initial_prefix":prefix,"current_state":row["context_state_history"][-1].float().contiguous(),
   "nominal_future_actions":future})
 return result

def worker_env():
 env=os.environ.copy();env.pop("LD_LIBRARY_PATH",None)
 env["PYTHONPATH"]=os.pathsep.join([str(ROOT/"source/booster_train"),str(ROOT.parent/"booster_assets/src"),env.get("PYTHONPATH","")]).rstrip(os.pathsep)
 env["PYTHONUNBUFFERED"]="1";return env

def run_worker(source,prefix_path,output,device,retries=5):
 if output.is_file():return torch.load(output,map_location="cpu",weights_only=False)["run"]
 command=[str(PYTHON),str(WORKER),"--mode","prefix_execute","--task",source["task"],
  "--checkpoint",str(source["checkpoint"]),"--output",str(output),"--ic",str(source["ic"]),
  "--seed",str(source["seed"]),"--sequence_horizon","20","--startup_warmup_max_steps","250",
  "--device",device,"--headless","--action_prefix",str(prefix_path),"--horizon","180"]
 output.parent.mkdir(parents=True,exist_ok=True)
 for attempt in range(retries):
  log=output.with_suffix(f".attempt{attempt+1}.log")
  with log.open("w") as stream:
   done=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=worker_env(),check=False)
  if done.returncode==0 and output.is_file():return torch.load(output,map_location="cpu",weights_only=False)["run"]
  if attempt + 1 < retries:
   cooldown=15*(attempt+1);print(f"[phase12-g] native startup failure; cooling {cooldown}s before retry {attempt+2}/{retries}",flush=True);time.sleep(cooldown)
 raise RuntimeError(f"worker failed {output}: {log.read_text(errors='replace').splitlines()[-30:]}")

def make_candidate(nominal,spec,std,groups):
 candidate=nominal.clone();delta=torch.zeros_like(candidate)
 if spec["family"]=="nominal":return candidate,delta
 start,end=spec["start"],spec["start"]+spec["duration"]
 phase=torch.arange(1,spec["duration"]+1,dtype=candidate.dtype)
 weight=torch.sin(torch.pi*phase/(spec["duration"]+1))
 for group,key in (("hip_pitch","hip"),("knee_pitch","knee")):
  if spec[key]:
   idx=groups[group];delta[start:end,idx]=spec[key]*weight[:,None]*std[idx][None]
 return candidate+delta,delta

def outcome_values(outcome):
 return {"forward_distance":float(outcome["forward_distance"]),"landing_vz":float(outcome["landing_vz"]),
  "max_height":float(outcome["max_height"]),"takeoff":bool(outcome["takeoff_detected"]),
  "landing":bool(outcome["landing_detected"]),"stable":bool(outcome["stable_landing"]),
  "fall":bool(outcome["fall"]),
  "valid_forward_distance":bool(outcome.get("valid_forward_distance",outcome["landing_detected"])),
  "valid_landing_vz":bool(outcome.get("valid_landing_vz",outcome["landing_detected"])),
  "valid_max_height":bool(outcome.get("valid_max_height",outcome["takeoff_detected"]))}

def process(source,cfg,d,std,specs,out):
 root=out/f"source_{source['index']:04d}_{source['uid']}";groups=d.resolve_joint_groups(list(source["baseline"]["joint_names_runtime_order"]))
 base=outcome_values(source["baseline"]["outcome"]);samples=[]
 for spec in specs:
  candidate,delta=make_candidate(source["nominal_future_actions"],spec,std,groups)
  if spec["family"]=="nominal":run=None;o=base;exact=True;path=source["baseline_path"]
  else:
   prefix=torch.cat((source["initial_prefix"],candidate),0);digest=d.tensor_sha(prefix)
   prefix_path=d.save_prefix(root/"prefixes"/f"{digest[:20]}.pt",prefix,{"phase":"12-G","source_uid":source["uid"],"spec":spec})
   path=root/"episodes"/f"{digest[:20]}.pt";run=run_worker(source,prefix_path,path,cfg.device)
   exact=d.state_prefix_exact(source["baseline"],run,source["anchor"])
   if not exact:raise RuntimeError(f"non-exact source {source['uid']} {spec['name']}")
   o=outcome_values(run["outcome"])
  samples.append({"source_uid":source["uid"],"split_group_uid":source["split_group_uid"],
   "candidate_name":spec["name"],"candidate_family":spec["family"],
   "current_state":source["current_state"],"nominal_future_actions":source["nominal_future_actions"],
   "candidate_future_actions":candidate,"action_delta_sequence":delta,
   "correction_params":torch.tensor([spec["hip"],spec["knee"],spec["start"]/20.,spec["duration"]/20.]),
   "alpha_hip":spec["hip"],"alpha_knee":spec["knee"],"start":spec["start"],"duration":spec["duration"],
   "baseline_outcome":base,"candidate_outcome":o,
   "delta_forward_distance":o["forward_distance"]-base["forward_distance"],
   "delta_landing_vz":o["landing_vz"]-base["landing_vz"],
   "delta_max_height":o["max_height"]-base["max_height"],
   "valid_delta_forward_distance":bool(base["valid_forward_distance"] and o["valid_forward_distance"]),
   "valid_delta_landing_vz":bool(base["valid_landing_vz"] and o["valid_landing_vz"]),
   "valid_delta_max_height":bool(base["valid_max_height"] and o["valid_max_height"]),
   "safe_candidate":bool(o["landing"] and o["stable"] and not o["fall"]),
   "pre_anchor_exact":bool(exact),"candidate_sequence_fully_executed":True,
   "artifact":str(path)})
 payload={"samples":samples,"metadata":{"phase":"12-G","source_uid":source["uid"],"candidate_count":len(samples)}}
 root.mkdir(parents=True,exist_ok=True);torch.save(payload,root/"samples.pt")
 (root/"report.json").write_text(json.dumps({"source_uid":source["uid"],"samples":len(samples),
  "safe":sum(x["safe_candidate"] for x in samples),"exact":all(x["pre_anchor_exact"] for x in samples)},indent=2)+"\n")
 return payload

def main():
 p=argparse.ArgumentParser();p.add_argument("--output_dir",default=str(ROOT/"outputs/phase12_g_delta_dataset"))
 p.add_argument("--sources",type=int,default=1);p.add_argument("--source_offset",type=int,default=0)
 p.add_argument("--candidate_limit",type=int);p.add_argument("--max_parallel",type=int,default=2)
 p.add_argument("--device",default="cuda:0");cfg=p.parse_args();out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
 specs=candidates()[:cfg.candidate_limit];protocol={"phase":"12-G","sources":cfg.sources,
  "source_offset":cfg.source_offset,"specs":specs,"full_candidate_count":len(candidates())}
 pp=out/"protocol.json"
 if pp.is_file() and json.load(open(pp))!=protocol:raise RuntimeError("protocol differs")
 pp.write_text(json.dumps(protocol,indent=2,sort_keys=True)+"\n")
 d=module("p12g_d",D_PATH);sources=load_sources(cfg.sources,cfg.source_offset);std=d.action_std();payloads=[]
 with ThreadPoolExecutor(max_workers=min(cfg.max_parallel,len(sources))) as pool:
  futures=[pool.submit(process,s,cfg,d,std,specs,out/"sources") for s in sources]
  for future in as_completed(futures):
   payloads.append(future.result());print(f"[phase12-g] sources={len(payloads)}/{len(sources)}",flush=True)
 samples=[x for p in payloads for x in p["samples"]]
 torch.save({"samples":samples,"metadata":{"phase":"12-G","source_groups":len(payloads),
  "candidates_per_source":len(specs),"source_group_split_required":True}},out/"dataset.pt")
 report={"source_groups":len(payloads),"samples":len(samples),"safe":sum(x["safe_candidate"] for x in samples),
  "fall":sum(x["candidate_outcome"]["fall"] for x in samples),"all_exact":all(x["pre_anchor_exact"] for x in samples),
  "dataset":str((out/"dataset.pt").resolve())}
 (out/"dataset_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n");print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
