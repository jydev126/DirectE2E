"""Score operators on frozen arrays. This module has no access to official outcomes."""
import numpy as np

SHARED = (1.,1.5,2.,2.5,3.)
BUDGETS = (.15,.25,.40)
WEIGHTS = (.05,.1,.2,.4,.8)
FLOOR = .5


def project(gt, poses):
    """Arclength of the terminal closest point, capped before a wrong-way excursion.

    Use the eight future rear-axle positions and origin. Never sum candidate
    progress or award a new segment after crossing the guard. An aligned
    overshoot past the expert endpoint saturates at the expert length.
    """
    ref = np.pad(gt[...,:2].astype(float),((0,0),(1,0),(0,0)))
    d = np.diff(ref,axis=1)
    length = np.linalg.norm(d,axis=-1)
    tangent = d/np.maximum(length[...,None],1e-12)
    arc = length.cumsum(1)
    result = np.empty(poses.shape[:2])
    departures = np.empty(poses.shape[:2],bool)
    for start in range(0,len(gt),512):
        ix = slice(start,start+512)
        x,y,h = np.moveaxis(poses[ix].astype(float),-1,0)
        best = np.full_like(x,np.inf)
        s = np.zeros_like(x)
        ok = np.zeros_like(x,dtype=bool)
        for j in range(8):
            dx = x - ref[ix,j,0,None,None]
            dy = y - ref[ix,j,1,None,None]
            ux,uy = tangent[ix,j,0,None,None],tangent[ix,j,1,None,None]
            L = length[ix,j,None,None]
            u = dx*ux+dy*uy
            along = np.clip(u,0,L)
            square = (dx-along*ux)**2+(dy-along*uy)**2
            closer = (L>1e-9) & (square<best)
            best = np.where(closer,square,best)
            s = np.where(closer,arc[ix,j,None,None]-L+along,s)
            # Lateral error relative to the nearest segment. Along-track
            # overshoot does not invalidate a correct trajectory.
            on_path = (np.abs(dx*uy-dy*ux)<=2.5) & (np.cos(h)*ux+np.sin(h)*uy>=.5)
            ok = np.where(closer,on_path,ok)
        end = np.logical_and.accumulate(ok,axis=2).sum(2)
        final = np.take_along_axis(s,np.maximum(end-1,0)[...,None],axis=2)[...,0]
        result[ix] = np.maximum(0,np.minimum(np.where(end>0,final,0),s[...,-1]))
        departures[ix] = end<8
    return arc[:,-1],np.minimum(result,arc[:, -1:]),departures


def progress(dgt, pred, rho):
    return np.where(dgt[:,None]<=2., 1., np.clip(pred/np.maximum(1e-12,rho*dgt[:,None]),0,1))


def components(v):
    z = v["z_safe"].astype(float)
    im = v["z_im"].astype(float)
    centered = im-im.max(axis=1,keepdims=True)
    logim = centered-np.log(np.exp(centered).sum(axis=1,keepdims=True))
    np.testing.assert_allclose(logim,v["log_im"],atol=5e-6,rtol=1e-6)
    native = .1*logim
    jerk = -.02*v["jerk_norm"].astype(float)
    safety = {}
    def term(j,t):
        if (j,t) not in safety:
            safety[j,t] = -(1.5,1.5,.5)[j]*np.logaddexp(0.,-z[...,j]/t)
        return safety[j,t]
    base = [term(j,1.) for j in range(3)]+[native,jerk]
    np.testing.assert_allclose(sum(base),v["score"],atol=1e-5,rtol=1e-6)
    def fixed(temps):
        return sum(term(j,t) for j,t in enumerate(temps))+jerk
    im_terms = {("native",0.,0.,0):native}
    delta = .1*centered
    for b in BUDGETS:
        im_terms["A2a",b,0.,0] = b*np.tanh(delta/b)
    for t in (1.5,2.,3.,4.):
        im_terms["A2b",0.,t,0] = delta/t
    for k in (16,64):
        std = np.partition(im,-k,axis=1)[:,-k:].std(axis=1,keepdims=True)
        for b in BUDGETS:
            im_terms["A2c",b,0.,k] = b*np.tanh(delta/np.maximum(std,FLOOR)/b)
    return base, fixed, im_terms
