"""Only the requested road-domain and stopped-collision regression checks."""
import json
import torch
from mmdet3d.models.fbbev.planner_head.mmp_geometry import safety_geometry, CENTER_OFFSET


def run(device):
    valid = torch.ones(1, 6, dtype=torch.bool, device=device)
    boxes = torch.zeros(1, 1, 6, 5, device=device)
    bv = torch.ones(1, 1, 6, dtype=torch.bool, device=device)
    sdf = torch.full((1, 288, 288), 10., device=device)
    hm = torch.ones(1, dtype=torch.bool, device=device)
    path = torch.tensor([0., 40.], device=device).expand(1, 1, 6, 2).clone().requires_grad_()
    geo = safety_geometry(path, valid, boxes, ~bv, sdf, hm)
    geo['road'].sum().backward()
    assert not geo['valid_road'].any() and geo['road'].item() == 0 and path.grad.abs().max().item() == 0
    assert not geo['dac'].any() and not geo['dac_valid'].any()
    # A known violation still supplies a negative label despite later unknown steps.
    partial = path.detach().clone(); partial[:, :, :3] = 0
    partial_geo = safety_geometry(partial, valid, boxes, ~bv, -sdf, hm)
    assert not partial_geo['dac'].any() and partial_geo['dac_valid'].all()
    results = {'outside_road_loss': float(geo['road']), 'outside_max_gradient': float(path.grad.abs().max()),
               'outside_dac_bce_valid': bool(geo['dac_valid'].any()), 'known_violation_supervised': True}
    for name, xy, axis in [('front', (4., 0.), 0), ('side', (CENTER_OFFSET, 1.7), 1)]:
        path = torch.zeros(1, 1, 6, 2, device=device, requires_grad=True)
        boxes[..., :2] = torch.tensor(xy, device=device); boxes[..., 2:4] = 2.
        geo = safety_geometry(path, valid, boxes, bv, sdf, hm, exempt_stopped=False)
        geo['coll'].sum().backward()
        # Gradient descent subtracts a positive gradient, away from the obstacle.
        assert geo['coll'].item() > 0 and not geo['nc'].any()
        assert torch.isfinite(path.grad).all() and path.grad[..., axis].sum() > 0
        offline = safety_geometry(path.detach(), valid, boxes, bv, sdf, hm, exempt_stopped=True)
        assert offline['coll'].item() == 0 and offline['nc'].all()
        results[name] = {'loss': float(geo['coll']), 'escape_gradient': float(path.grad[..., axis].sum()), 'nc': False}
    boxes[..., 0] = torch.linspace(-1.8, -1., 6, device=device)
    boxes[..., 1] = 0; boxes[..., 2:4] = 1.
    rear = safety_geometry(torch.zeros_like(path), valid, boxes, bv, sdf, hm, exempt_stopped=False)
    assert rear['coll'].item() == 0 and rear['nc'].all()
    results['rear_exempt'] = True
    return results


if __name__ == '__main__':
    torch.set_num_threads(2)
    result = {device: run(device) for device in ['cpu', 'cuda']}
    print(json.dumps(dict(passed=True, results=result), indent=2))
