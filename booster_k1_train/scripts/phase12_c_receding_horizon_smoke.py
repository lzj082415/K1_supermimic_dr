#!/usr/bin/env python3
"""Phase 12-C process-isolated receding-horizon paired smoke evaluation."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path('/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python')
WORKER=ROOT/'scripts/process_isolated_replay_worker.py'
SOURCE=ROOT/'outputs/phase12_b_online_smoke/discovery/source_seed_25001'
PREDICTOR_GLOB=str(ROOT/'outputs/phase11_2_final_500/validation/state_future_action/seed_*/best.pt')
CANDIDATE_NAMES=['nominal','hip_pitch_full_a0.1_minus','hip_pitch_full_a0.1_plus','knee_pitch_full_a0.1_minus','knee_pitch_full_a0.1_plus']

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output_dir',default=str(ROOT/'outputs/phase12_c_receding_smoke'))
    p.add_argument('--max_parallel',type=int,default=2)
    p.add_argument('--targets',nargs='+',type=float,default=(0.03,0.05,0.07))
    return p.parse_args()

def env():
    e=os.environ.copy(); e.pop('LD_LIBRARY_PATH',None)
    e['PYTHONPATH']=os.pathsep.join([str(ROOT/'source/booster_train'),str(ROOT.parent/'booster_assets/src'),e.get('PYTHONPATH','')]).rstrip(os.pathsep)
    e['PYTHONUNBUFFERED']='1'; return e

def base_command(output:Path,target:float,method:str,forced=None):
    cmd=[str(PYTHON),str(WORKER),'--mode','receding','--task','Booster-K1-LongJump-GoalDistance005-Eval-v0',
      '--checkpoint',str(ROOT/'logs/rsl_rl/strict_goal_phase8_005/2026-08-24_13-36-43_phase8_005/model_1998.pt'),
      '--output',str(output),'--ic',str(SOURCE/'initial_condition.pt'),'--baseline',str(SOURCE/'baseline.pt'),
      '--fixed_dataset',str(ROOT/'outputs/phase10_b_future_outcome_dataset/shards/phase8_1_nominal.npz'),
      '--seed','25001','--horizon','180','--intervention_step','7','--sequence_horizon','20',
      '--target_distance',str(target),'--selection_method',method,'--replan_interval','5','--correction_blocks','2',
      '--candidate_alphas','0.1','--candidate_groups','hip_pitch','knee_pitch',
      '--predictor_checkpoint_glob',PREDICTOR_GLOB,'--startup_warmup_max_steps','250','--device','cuda:0','--headless']
    if forced is not None: cmd += ['--forced_candidate_indices',*(str(x) for x in forced)]
    return cmd

def run_one(output,target,method,forced=None):
    if output.is_file(): return output
    output.parent.mkdir(parents=True,exist_ok=True); log=output.with_suffix('.log')
    with log.open('w') as f: r=subprocess.run(base_command(output,target,method,forced),stdout=f,stderr=subprocess.STDOUT,env=env(),check=False)
    if r.returncode or not output.is_file(): raise RuntimeError(f'worker failed: {output}; tail={log.read_text(errors="replace").splitlines()[-20:]}')
    return output

def load(path): return torch.load(path,map_location='cpu',weights_only=False)['run']
def stable_index(uid,target,count,seed,block):
    token=f'{seed}:{uid}:{block}:{target:.9f}'.encode(); return int.from_bytes(hashlib.sha256(token).digest()[:8],'big')%count

def main():
    cfg=parse_args(); out=Path(cfg.output_dir); grid=out/'oracle_grid'; grid.mkdir(parents=True,exist_ok=True)
    jobs=[]
    with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
      for a,b in itertools.product(range(5),repeat=2):
        path=grid/f'schedule_{a}_{b}.pt'; jobs.append(pool.submit(run_one,path,0.05,'forced',(a,b)))
      for f in as_completed(jobs): print('[phase12-c] complete',f.result().name,flush=True)
    predictor={}
    with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
      fs={pool.submit(run_one,out/f'predictor_target{int(round(t*100)):03d}.pt',t,'predictor'):t for t in cfg.targets}
      for f,t in fs.items(): predictor[t]=load(f.result())
    schedules={(a,b):load(grid/f'schedule_{a}_{b}.pt') for a,b in itertools.product(range(5),repeat=2)}
    uid=next(iter(schedules.values()))['fresh_reset_adoption']['initial_condition_uid'] if 'initial_condition_uid' in next(iter(schedules.values()))['fresh_reset_adoption'] else 'f44995e66b4344d7933d'
    nominal=schedules[(0,0)]; rows=[]
    for target in cfg.targets:
      pr=predictor[target]; ps=tuple(int(x['selected_index']) for x in pr['replans'])
      random_schedule=tuple(stable_index(uid,target,5,12012,b) for b in range(2))
      random=schedules[random_schedule]
      oracle_schedule,oracle=min(schedules.items(),key=lambda kv:abs(float(kv[1]['outcome']['forward_distance'])-target))
      def item(run):
        o=run['outcome']; return {'distance':float(o['forward_distance']),'error':abs(float(o['forward_distance'])-target),'qualified_takeoff':bool(o['takeoff_detected']),'landing':bool(o['landing_detected']),'stable':bool(o['stable_landing']),'fall':bool(o['fall'])}
      rows.append({'target':target,'predictor_schedule':ps,'random_schedule':random_schedule,'oracle_schedule':oracle_schedule,
        'predictor_schedule_replay_exact':bool(torch.equal(pr['executed_actions'],schedules[ps]['executed_actions'])),'nominal':item(nominal),'predictor':item(pr),'random':item(random),'oracle':item(oracle)})
    def mean(method,key='error'): return float(np.mean([r[method][key] for r in rows]))
    improved=sum(r['predictor']['error']<r['nominal']['error']-1e-12 for r in rows)
    safe=all(r['predictor']['qualified_takeoff'] and r['predictor']['landing'] and r['predictor']['stable'] and not r['predictor']['fall'] for r in rows)
    report={'phase':'12-C-receding-horizon-smoke','scope':'one independent source; fixed two replans; not statistical evidence',
      'controller':{'replan_interval_steps':5,'replans':2,'correction_steps':10,'correction_window':'pre-takeoff through early airborne','late_landing_handoff_to_nominal_ppo':True,'nominal_future_source':'cached same-source PPO baseline action plan','candidates':CANDIDATE_NAMES},
      'rows':rows,'mean_error':{m:mean(m) for m in ('nominal','random','predictor','oracle')},
      'predictor_improved_targets':improved,'target_count':len(rows),'predictor_all_complete_skill':safe,'all_predictor_schedule_replays_exact':all(r['predictor_schedule_replay_exact'] for r in rows)}
    report['mean_improvement_vs_nominal']=report['mean_error']['nominal']-report['mean_error']['predictor']
    report['mean_oracle_regret']=report['mean_error']['predictor']-report['mean_error']['oracle']
    passed=report['mean_improvement_vs_nominal']>0 and improved>=2 and safe
    report['decision']='PASS_SMOKE' if passed else 'FAIL_SMOKE'
    report['relative_improvement_vs_nominal']=report['mean_improvement_vs_nominal']/report['mean_error']['nominal']
    report['safety']={method:{
      'qualified_takeoff_rate':float(np.mean([r[method]['qualified_takeoff'] for r in rows])),
      'landing_rate':float(np.mean([r[method]['landing'] for r in rows])),
      'stable_landing_rate':float(np.mean([r[method]['stable'] for r in rows])),
      'fall_rate':float(np.mean([r[method]['fall'] for r in rows])),
    } for method in ('nominal','random','predictor','oracle')}
    report['interpretation']={
      'control_value':'positive but small in this conservative candidate set',
      'phase12_b1_stable_rate_comparable':False,
      'stability_note':'Phase 12-B.1 stopped after the first 25 elapsed post-landing steps; Phase 12-C continues until stable/fall/boundary.',
      'next_gate':'replace cached nominal plan with deployable online nominal-sequence generation, then repeat on independent sources',
      'deployment_limitation':'The PPO baseline future sequence is cached from the same source trajectory; this smoke is receding selection/execution, not yet a deployable real-time planner.',
    }
    (out/'phase12_c_smoke_report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__': main()
