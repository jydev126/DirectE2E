"""Independent CPU/PPU parity for broadcast geometry; no model/data required."""
import json
import torch

torch.manual_seed(7)
print(json.dumps(dict(torch_version=torch.__version__, device=torch.cuda.get_device_name(0),
    matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32)),flush=True)
results = []
for dim, points, label in [(3, 6*118*16*44, 'bda'), (4, 128*128, 'history'), (4, 42, 'trajectory')]:
    for batch in (1, 2, 4, 8):
        matrix = torch.randn(batch,dim,dim)
        x = torch.randn(batch,points,dim)
        ref = torch.bmm(matrix, x.transpose(1,2)).transpose(1,2)
        a,b = matrix.cuda(),x.cuda()
        broadcast = (a[:,None] @ b[...,None]).squeeze(-1)
        bmm = torch.bmm(a,b.transpose(1,2)).transpose(1,2)
        # Match high-rank singleton broadcasting in the two model sites.
        highrank = (a.view(batch,1,1,1,1,dim,dim) @ b.view(batch,1,1,1,points,dim,1)).reshape_as(b)
        row = dict(label=label,batch=batch,broadcast_error=float((broadcast.cpu()-ref).abs().max()),
            highrank_error=float((highrank.cpu()-ref).abs().max()), bmm_error=float((bmm.cpu()-ref).abs().max()))
        results.append(row)
        print(json.dumps(row),flush=True)
print('EXPLICIT_BMM_PASS', all(r['bmm_error'] < 1e-4 for r in results),flush=True)
assert all(r['bmm_error'] < 1e-4 for r in results)
