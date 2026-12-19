"""One winner/runner-up pair per rank, from the exact frozen BEV."""
import base64
import torch
from .watch import dump


def heat(value,kind):
    a = value.detach().cpu().numpy().astype('<f4')
    return dict(kind=kind,extent=[-52,100,-52,52],shape=list(a.shape),
                raw=base64.b64encode(a).decode(),vmax=max(float(a.max()),1e-20))


@torch.enable_grad()
def explain(out,token,model,bev,x,pred):
    from mmdet3d.models.fbbev.planner_head.v3_sampling import DeterministicSampling
    maps = {}
    scorer = model.planner_head.scorer
    a = int(pred['selected'][0])
    logits = pred['score'][0].clone()
    logits[a] = -torch.inf
    b = int(logits.argmax())
    def capture(module,args,result):
        with torch.no_grad():
            _,w = module.forward(*args[:3],need_weights=True)
            maps['scorer cross attention'] = heat(w[0,a].reshape(13,19),'Attention')
    hook = scorer.blocks[-1].cross.register_forward_hook(capture)
    try:
        args = (pred['layers'][-1]['traj_8'],x['ego_status'],x['command'])
        # Compare inference to inference. Backprop uses a separate attention
        # path and deterministic sampling, with a measured logit delta.
        with torch.no_grad():
            ref,ref_im = scorer(bev,*args)
            torch.testing.assert_close(ref,pred['z_safe'],atol=.001,rtol=1e-4)
            torch.testing.assert_close(ref_im,pred['z_im'],atol=.001,rtol=1e-4)
        hook.remove()
        with DeterministicSampling():
            bev = bev.detach().requires_grad_(True)
            safe,im = scorer(bev,*args)
            delta = float((safe.detach()-ref).abs().max())
            print("attribution inference matched, gradient path max abs",delta,flush=True)
            assert torch.isfinite(safe).all() and torch.isfinite(im).all()
            logp = im.log_softmax(-1)
            score = (torch.nn.functional.logsigmoid(safe)*safe.new_tensor([1.5,1.5,.5])).sum(-1)+.1*logp
            for key,value in [('road',safe[0,a,0]),('collision',safe[0,a,1]),('headway',safe[0,a,2]),
                              ('imitation',logp[0,a]),('score gap',score[0,a]-score[0,b])]:
                grad, = torch.autograd.grad(value,bev,retain_graph=True)
                maps[key] = heat((grad[0]*bev[0]).norm(dim=0),'Input × Grad')
    finally:
        hook.remove()
    dump(out/'attribution_checks'/(token+'.json'),dict(token=token,gradient_logit_max_abs=delta))
    dump(out/'attribution'/(token+'.json'),dict(token=token,method=f'scorer_{a}_{b}',heatmaps=maps))
