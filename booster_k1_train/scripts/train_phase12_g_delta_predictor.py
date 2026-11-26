#!/usr/bin/env python3
"""Train Phase 12-G state-dependent Delta-Outcome Predictor."""
from __future__ import annotations
import argparse,json,math,random
from dataclasses import asdict,dataclass
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,Dataset

@dataclass
class Norm:
 state_mean:list[float];state_std:list[float];nominal_mean:list[float];nominal_std:list[float]
 delta_mean:list[float];delta_std:list[float];param_mean:list[float];param_std:list[float]
 target_mean:list[float];target_std:list[float]

def load_data(paths):
 samples=[]
 for p in paths:samples.extend(torch.load(p,map_location="cpu",weights_only=False)["samples"])
 groups=sorted({x["split_group_uid"] for x in samples});by={g:[] for g in groups}
 for x in samples:
  if x["pre_anchor_exact"] and x["candidate_sequence_fully_executed"]:by[x["split_group_uid"]].append(x)
 names=None;kept=[]
 for g in groups:
  rows=sorted(by[g],key=lambda x:x["candidate_name"])
  current=[x["candidate_name"] for x in rows]
  if names is None:names=current
  if current==names:kept.append(rows)
 if len(kept)<5:raise ValueError("need >=5 complete source groups")
 def stack(key):return torch.stack([torch.stack([x[key] for x in rows]) for rows in kept]).float()
 target=torch.tensor([[[x["delta_forward_distance"],x["delta_landing_vz"],x["delta_max_height"]] for x in rows] for rows in kept]).float()
 valid=torch.tensor([[[x.get("valid_delta_forward_distance",True),x.get("valid_delta_landing_vz",True),x.get("valid_delta_max_height",True)] for x in rows] for rows in kept]).bool()
 safe=torch.tensor([[x["safe_candidate"] for x in rows] for rows in kept]).float()
 base=torch.tensor([[rows[0]["baseline_outcome"]["forward_distance"]] for rows in kept]).float()
 return {"state":torch.stack([rows[0]["current_state"] for rows in kept]).float(),
  "nominal":torch.stack([rows[0]["nominal_future_actions"] for rows in kept]).float(),
  "delta":stack("action_delta_sequence"),"params":stack("correction_params"),"target":target,
  "valid":valid,"safe":safe,"baseline_distance":base,"groups":[rows[0]["split_group_uid"] for rows in kept],
  "candidate_names":names}

def split_groups(n,seed):
 ids=list(range(n));random.Random(seed).shuffle(ids);nv=max(1,round(.1*n));nt=max(1,round(.1*n))
 return {"test":ids[:nt],"validation":ids[nt:nt+nv],"train":ids[nt+nv:]}

def ms(x,dims):
 return x.mean(dims),x.std(dims,unbiased=False).clamp_min(1e-6)

def fit_norm(d,ids):
 s=d["state"][ids];n=d["nominal"][ids];a=d["delta"][ids];p=d["params"][ids];t=d["target"][ids]
 sm,ss=ms(s,(0,));nm,ns=ms(n,(0,1));am,ass=ms(a,(0,1,2));pm,ps=ms(p,(0,1))
 tm=[];ts=[]
 for k in range(3):
  v=t[:,:,k][d["valid"][ids,:,k]];tm.append(float(v.mean()));ts.append(max(float(v.std(unbiased=False)),1e-6))
 return Norm(sm.tolist(),ss.tolist(),nm.tolist(),ns.tolist(),am.tolist(),ass.tolist(),pm.tolist(),ps.tolist(),tm,ts)

class Groups(Dataset):
 def __init__(self,d,ids,norm):
  self.d=d;self.ids=ids;self.n=norm
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  j=self.ids[i];n=self.n
  return {"state":(self.d["state"][j]-torch.tensor(n.state_mean))/torch.tensor(n.state_std),
   "nominal":(self.d["nominal"][j]-torch.tensor(n.nominal_mean))/torch.tensor(n.nominal_std),
   "delta":(self.d["delta"][j]-torch.tensor(n.delta_mean))/torch.tensor(n.delta_std),
   "params":(self.d["params"][j]-torch.tensor(n.param_mean))/torch.tensor(n.param_std),
   "target":self.d["target"][j],"valid":self.d["valid"][j],"safe":self.d["safe"][j],
   "baseline_distance":self.d["baseline_distance"][j],"index":torch.tensor(j)}

class DeltaOutcomePredictor(nn.Module):
 def __init__(self,state_dim=59,action_dim=22,d_model=128):
  super().__init__()
  self.state=nn.Sequential(nn.Linear(state_dim,d_model),nn.GELU(),nn.LayerNorm(d_model),nn.Linear(d_model,d_model),nn.GELU())
  self.nominal_proj=nn.Linear(action_dim,d_model);self.delta_proj=nn.Linear(action_dim,d_model)
  self.pos=nn.Parameter(torch.randn(1,20,d_model)*.02)
  layer=nn.TransformerEncoderLayer(d_model,4,256,.1,"gelu",batch_first=True,norm_first=True)
  self.nominal_encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
  self.delta_encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
  self.param=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,d_model))
  self.trunk=nn.Sequential(nn.Linear(4*d_model,256),nn.GELU(),nn.LayerNorm(256),nn.Linear(256,128),nn.GELU())
  self.reg=nn.Linear(128,3);self.safety=nn.Linear(128,1)
 def forward(self,state,nominal,delta,params):
  b,c=delta.shape[:2];sc=self.state(state)[:,None,:].expand(-1,c,-1)
  nc=self.nominal_encoder(self.nominal_proj(nominal)+self.pos).mean(1)[:,None,:].expand(-1,c,-1)
  x=delta.reshape(b*c,20,-1);dc=self.delta_encoder(self.delta_proj(x)+self.pos).mean(1).reshape(b,c,-1)
  pc=self.param(params);h=self.trunk(torch.cat((sc,nc,dc,pc),-1))
  return self.reg(h),self.safety(h).squeeze(-1)

def losses(
 pred,logit,b,norm,rank_weight,safety_weight,
 short_candidate_mask=None,short_reg_weight=0.0,short_rank_weight=0.0,
):
 mean=torch.tensor(norm.target_mean,device=pred.device);std=torch.tensor(norm.target_std,device=pred.device)
 true=(b["target"].to(pred.device)-mean)/std;valid=b["valid"].to(pred.device)
 element=nn.functional.smooth_l1_loss(pred,true,reduction="none")
 reg=element[valid].mean()
 safe=nn.functional.binary_cross_entropy_with_logits(logit,b["safe"].to(pred.device))
 raw=pred[:,:,0]*std[0]+mean[0];truth=b["target"][:,:,0].to(pred.device);base=b["baseline_distance"].to(pred.device)
 rank=[]
 for target in (.03,.05,.07):
  ps=-torch.abs(base+raw-target);ts=-torch.abs(base+truth-target)
  pd=ps[:,:,None]-ps[:,None,:];td=ts[:,:,None]-ts[:,None,:]
  vm=b["valid"][:,:,0].to(pred.device);pair_valid=vm[:,:,None]&vm[:,None,:]
  mask=torch.triu(torch.ones_like(pd,dtype=torch.bool),1)&pair_valid&(td.abs()>1e-5)
  rank.append(nn.functional.softplus(-torch.sign(td[mask])*pd[mask]).mean())
 ranking=torch.stack(rank).mean()
 short_reg=pred.new_zeros(())
 short_ranking=pred.new_zeros(())
 if short_candidate_mask is not None:
  short_candidate_mask=short_candidate_mask.to(pred.device)
  short_valid=valid[:,:,0]&short_candidate_mask[None,:]
  if short_valid.any():short_reg=element[:,:,0][short_valid].mean()
  goal=.03
  ps=-torch.abs(base+raw-goal);ts=-torch.abs(base+truth-goal)
  pd=ps[:,:,None]-ps[:,None,:];td=ts[:,:,None]-ts[:,None,:]
  vm=b["valid"][:,:,0].to(pred.device)
  pair_valid=vm[:,:,None]&vm[:,None,:]
  short_pair=short_candidate_mask[None,:,None]&short_candidate_mask[None,None,:]
  mask=torch.triu(torch.ones_like(pd,dtype=torch.bool),1)&pair_valid&short_pair&(td.abs()>1e-5)
  if mask.any():short_ranking=nn.functional.softplus(-torch.sign(td[mask])*pd[mask]).mean()
 total=(reg+rank_weight*ranking+safety_weight*safe
        +short_reg_weight*short_reg+short_rank_weight*short_ranking)
 return total,{"reg":reg.item(),"ranking":ranking.item(),"safety":safe.item(),
  "short_reg":short_reg.item(),"short_ranking":short_ranking.item()}

def metrics(model,loader,norm,device):
 model.eval();P=[];T=[];V=[];S=[];L=[];B=[];I=[]
 with torch.inference_mode():
  for b in loader:
   p,l=model(b["state"].to(device),b["nominal"].to(device),b["delta"].to(device),b["params"].to(device))
   std=torch.tensor(norm.target_std,device=device);mean=torch.tensor(norm.target_mean,device=device)
   P.append((p*std+mean).cpu());T.append(b["target"]);V.append(b["valid"]);S.append(b["safe"]);L.append(l.cpu());B.append(b["baseline_distance"]);I.append(b["index"])
 p,t,v,s,l,b,idx=map(torch.cat,(P,T,V,S,L,B,I));out={"regression":{}}
 for k,name in enumerate(("delta_forward_distance","delta_landing_vz","delta_max_height")):
  e=(p[:,:,k]-t[:,:,k])[v[:,:,k]];out["regression"][name]={"mae":float(e.abs().mean()),"rmse":float(e.square().mean().sqrt())}
 mask=t[:,:,0].abs()>1e-5;out["delta_sign_accuracy"]=float((torch.sign(p[:,:,0][mask])==torch.sign(t[:,:,0][mask])).float().mean())
 pd=p[:,:,0,None]-p[:,None,:,0];td=t[:,:,0,None]-t[:,None,:,0];pm=torch.triu(torch.ones_like(pd,dtype=torch.bool),1)&(td.abs()>1e-5)
 out["pairwise_ranking_accuracy"]=float((torch.sign(pd[pm])==torch.sign(td[pm])).float().mean())
 predsafe=torch.sigmoid(l)>=.5;target_rows={}
 for goal in (.03,.05,.07):
  pe=(b+p[:,:,0]-goal).abs();te=(b+t[:,:,0]-goal).abs();chosen=[];oracle=[];correct=[]
  for i in range(len(p)):
   allowed=torch.where(predsafe[i])[0]
   if not len(allowed):allowed=torch.tensor([int(torch.sigmoid(l[i]).argmax())])
   ci=int(allowed[pe[i,allowed].argmin()]);truthsafe=torch.where(s[i].bool())[0]
   oi=int(truthsafe[te[i,truthsafe].argmin()]) if len(truthsafe) else int(te[i].argmin())
   chosen.append(float(te[i,ci]));oracle.append(float(te[i,oi]));correct.append(ci==oi)
  target_rows[str(goal)]={"selected_actual_error":float(np.mean(chosen)),"oracle_error":float(np.mean(oracle)),
   "oracle_regret":float(np.mean(np.array(chosen)-np.array(oracle))),"best_candidate_accuracy":float(np.mean(correct))}
 out["target_ranking"]=target_rows;out["_raw"]={"group_index":idx.tolist()}
 label=s.numpy().reshape(-1);score=torch.sigmoid(l).numpy().reshape(-1)
 try:
  from sklearn.metrics import roc_auc_score,average_precision_score,f1_score
  out["safety"]={"auroc":float(roc_auc_score(label,score)) if len(set(label))==2 else float("nan"),
   "auprc":float(average_precision_score(label,score)) if label.sum() else float("nan"),
   "f1":float(f1_score(label,score>=.5)),"positive":int(label.sum()),"negative":int(len(label)-label.sum())}
 except Exception:out["safety"]={"positive":int(label.sum()),"negative":int(len(label)-label.sum())}
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument("--datasets",nargs="+",required=True);p.add_argument("--output_dir",required=True)
 p.add_argument("--seeds",nargs="+",type=int,default=(42,43,44));p.add_argument("--split_seed",type=int,default=12012)
 p.add_argument("--epochs",type=int,default=100);p.add_argument("--patience",type=int,default=15);p.add_argument("--batch_size",type=int,default=16)
 p.add_argument("--lr",type=float,default=3e-4);p.add_argument("--rank_weight",type=float,default=.5);p.add_argument("--safety_weight",type=float,default=.25)
 p.add_argument("--split_manifest",default=None,
  help="Reuse an existing source-group split instead of generating a new split.")
 p.add_argument("--short_reg_weight",type=float,default=0.0)
 p.add_argument("--short_rank_weight",type=float,default=0.0)
 p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu");cfg=p.parse_args()
 out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True);d=load_data(cfg.datasets)
 if cfg.split_manifest:
  frozen=json.loads(Path(cfg.split_manifest).read_text());lookup={uid:i for i,uid in enumerate(d["groups"])}
  split={name:[lookup[uid] for uid in frozen[name]] for name in ("train","validation","test")}
  if set(sum(split.values(),[]))!=set(range(len(d["groups"]))):raise ValueError("split manifest does not cover dataset exactly")
 else:split=split_groups(len(d["groups"]),cfg.split_seed)
 (out/"split_manifest.json").write_text(json.dumps({k:[d["groups"][i] for i in v] for k,v in split.items()},indent=2)+"\n")
 short_names={"nominal","hip-0.20_knee+0.00_s5_T10","hip-0.10_knee+0.00_s5_T10",
  "hip+0.00_knee-0.10_s5_T10","hip+0.10_knee+0.00_s5_T10","hip+0.20_knee+0.00_s5_T10"}
 short_mask=torch.tensor([name in short_names for name in d["candidate_names"]],dtype=torch.bool)
 reports=[]
 for seed in cfg.seeds:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);device=torch.device(cfg.device);norm=fit_norm(d,split["train"])
  loaders={k:DataLoader(Groups(d,v,norm),batch_size=cfg.batch_size,shuffle=k=="train") for k,v in split.items()}
  model=DeltaOutcomePredictor().to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=1e-4)
  best=math.inf;wait=0;history=[];sd=out/f"seed_{seed}";sd.mkdir(exist_ok=True)
  for epoch in range(cfg.epochs):
   model.train();train=[]
   for b in loaders["train"]:
    opt.zero_grad();pr,lo=model(b["state"].to(device),b["nominal"].to(device),b["delta"].to(device),b["params"].to(device))
    loss,parts=losses(pr,lo,b,norm,cfg.rank_weight,cfg.safety_weight,short_mask,
     cfg.short_reg_weight,cfg.short_rank_weight);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();train.append(loss.item())
   val=metrics(model,loaders["validation"],norm,device);score=val["regression"]["delta_forward_distance"]["mae"]
   history.append({"epoch":epoch,"train_loss":float(np.mean(train)),"validation_delta_mae":score})
   if score<best:best=score;wait=0;torch.save({"model":model.state_dict(),"norm":asdict(norm),"config":vars(cfg),"epoch":epoch},sd/"best.pt")
   else:wait+=1
   if wait>=cfg.patience:break
  ck=torch.load(sd/"best.pt",map_location=device,weights_only=False);model.load_state_dict(ck["model"])
  report={"seed":seed,"best_epoch":ck["epoch"],"parameters":sum(x.numel() for x in model.parameters()),
   "validation":metrics(model,loaders["validation"],norm,device),"test":metrics(model,loaders["test"],norm,device),"history":history}
  torch.save({"model":model.state_dict(),"norm":asdict(norm),"config":vars(cfg),"report":report},sd/"final.pt")
  (sd/"report.json").write_text(json.dumps(report,indent=2,allow_nan=True)+"\n");reports.append(report)
 summary={"phase":"12-G.2" if cfg.short_reg_weight or cfg.short_rank_weight else "12-G","groups":len(d["groups"]),"candidates_per_group":len(d["candidate_names"]),
  "short_candidate_names":sorted(short_names),"seeds":cfg.seeds,"reports":reports}
 (out/"training_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=True)+"\n");print(json.dumps({"groups":len(d["groups"]),"seeds":cfg.seeds},sort_keys=True))
if __name__=="__main__":main()
