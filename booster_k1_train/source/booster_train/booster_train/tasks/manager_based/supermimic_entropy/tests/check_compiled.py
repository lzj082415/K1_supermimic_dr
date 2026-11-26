"""Bounded native CUDA compile/eager conformance test, local algorithms only."""
import argparse
import json
from pathlib import Path
import runpy
import time
import torch


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    runpy.run_path(str(Path(__file__).resolve().parent/'conftest.py'))
    from test_supermimic import setup
    from supermimic_entropy_test_impl.algorithm import SuperMimic,fixed_parameters
    cfg,task,replay=setup.__wrapped__()
    cfg.compile_mode='default'
    task=task.to('cuda')
    torch.backends.cuda.matmul.allow_tf32=False
    model=SuperMimic(task,cfg,'cuda')
    torch.nn.init.normal_(model.world.dynamics[-1].weight,std=.001)
    seed=replay.sample_seeds(2,'cuda')
    action=torch.randn(2,22,device='cuda',requires_grad=True)*.1
    results={}
    with fixed_parameters(model.world):
        start=time.perf_counter()
        compiled=model.imagined_step(seed['state'],action,seed['prev_action'],seed['context'],seed['phase'])
        grad1=torch.autograd.grad(compiled[1].sum()+.01*compiled[0].square().sum(),action)[0]
        torch.cuda.synchronize();results['imagination_compile_and_first_backward_seconds']=time.perf_counter()-start
        eager=model._imagined_step(seed['state'],action,seed['prev_action'],seed['context'],seed['phase'])
        grad2=torch.autograd.grad(eager[1].sum()+.01*eager[0].square().sum(),action)[0]
        results['imagination_forward_max_abs']=max((a-b).abs().max().item() for a,b in zip(compiled,eager))
        results['imagination_gradient_max_abs']=(grad1-grad2).abs().max().item()
        assert all(torch.allclose(a,b,atol=2e-5,rtol=2e-4) for a,b in zip(compiled,eager))
        assert torch.allclose(grad1,grad2,atol=2e-5,rtol=2e-3)
    target=seed['state'].clone();target[:,0]+=.01
    done=torch.zeros(2,device='cuda')
    start=time.perf_counter()
    out=model.model_step(seed['state'],action.detach(),seed['context'],target,done,seed['phase'])
    loss=out[1].sum()+out[2].sum()
    p=model.world.dynamics[-1].weight
    g1=torch.autograd.grad(loss,p)[0]
    torch.cuda.synchronize();results['model_compile_and_first_backward_seconds']=time.perf_counter()-start
    eager=model._model_step(seed['state'],action.detach(),seed['context'],target,done,seed['phase'])
    g2=torch.autograd.grad(eager[1].sum()+eager[2].sum(),p)[0]
    results['model_forward_max_abs']=max((a-b).abs().max().item() for a,b in zip(out,eager))
    results['model_gradient_max_abs']=(g1-g2).abs().max().item()
    assert all(torch.allclose(a,b,atol=2e-5,rtol=2e-4) for a,b in zip(out,eager))
    assert torch.allclose(g1,g2,atol=2e-4,rtol=2e-3)
    results['passed']=True
    results['scope']='Small MLPs, real K1 FK/reward/state semantics; not a formal throughput benchmark.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
