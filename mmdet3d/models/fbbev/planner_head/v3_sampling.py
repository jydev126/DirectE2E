"""Deterministic first-order bilinear sampling, scoped to the V3-A forward."""
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


class Bilinear(torch.autograd.Function):
    """Keep native forward. Use deterministic index_add for the four-corner adjoint."""
    @staticmethod
    def forward(ctx, x, grid, padding):
        ctx.padding = padding
        ctx.save_for_backward(x, grid)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode=padding, align_corners=False)

    @staticmethod
    def backward(ctx, grad):
        x, grid = ctx.saved_tensors
        b, c, h, w = x.shape
        g = grad.permute(0, 2, 3, 1).reshape(-1, c)
        uv = grid.reshape(b, -1, 2)
        scales = uv.new_tensor([w, h]) * .5
        raw = (uv + 1.) * scales - .5
        if ctx.padding == 'border':
            upper = uv.new_tensor([w - 1., h - 1.])
            xy = torch.minimum(raw.clamp_min(0), upper)
        else:
            xy = raw
        lo = xy.floor()
        ix, iy = lo.long().unbind(-1)
        fx, fy = (xy - lo).unbind(-1)
        batch = torch.arange(b, device=grid.device)[:, None] * (h * w)
        dx = x.new_zeros(b * h * w, c) if ctx.needs_input_grad[0] else None
        dg = torch.zeros_like(raw) if ctx.needs_input_grad[1] else None
        if dg is not None:
            flat = x.permute(0, 2, 3, 1).reshape(-1, c)
        for j in range(2):
            for i in range(2):
                u, v = ix + i, iy + j
                ok = (0 <= u) & (u < w) & (0 <= v) & (v < h)
                index = (batch + v.clamp(0, h-1) * w + u.clamp(0, w-1)).flatten()
                wx, wy = (fx if i else 1.-fx), (fy if j else 1.-fy)
                if dx is not None:
                    dx.index_add_(0, index, g * (wx * wy * ok).reshape(-1, 1))
                if dg is not None:
                    dot = (flat.index_select(0, index) * g).sum(-1).view_as(fx) * ok
                    dg[..., 0].add_(dot * wy * (1 if i else -1))
                    dg[..., 1].add_(dot * wx * (1 if j else -1))
        if dg is not None:
            if ctx.padding == 'border':
                dg = dg * ((raw > 0) & (raw < upper))
            dg = (dg * scales).reshape_as(grid)
        if dx is not None:
            dx = dx.view(b, h, w, c).permute(0, 3, 1, 2)
        return dx, dg, None


class DeterministicSampling(TorchFunctionMode):
    """No global monkey-patching, and no change to the original visual modules."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.grid_sample and torch.is_grad_enabled():
            x, grid = args[:2]
            if x.requires_grad or grid.requires_grad:
                padding = kwargs.get('padding_mode', 'zeros')
                if (len(args) != 2 or kwargs.get('mode', 'bilinear') != 'bilinear'
                        or kwargs.get('align_corners') is not False or padding not in ('zeros', 'border')):
                    raise ValueError('Unsupported grid sampler')
                return Bilinear.apply(x, grid, padding)
        if func is F.adaptive_avg_pool2d and torch.is_grad_enabled():
            x = args[0]
            out = args[1] if len(args) > 1 else kwargs['output_size']
            oh, ow = (out, out) if isinstance(out, int) else out
            b, c, h, w = x.shape
            if h % oh or w % ow:
                raise ValueError('Nonintegral pooling stride')
            return x.reshape(b, c, oh, h//oh, ow, w//ow).mean((3, 5))
        return func(*args, **kwargs)
