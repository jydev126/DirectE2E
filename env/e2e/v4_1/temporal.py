"""V5.1-D windows. Existing teacher rows are read-only, new rows live with V5.1-D."""
import os,json
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
from env.e2e.v5dt import cache,data
from .data import V41Dataset,collate_labels
from .io import read,save,sha
from .recipes import config
from .runtime import setup

NEW=Path(config('t')['work_dir'])/'cache'

class Windows(data.Windows):
    def __init__(self,split,gate):
        self.dataset=V41Dataset(config('t'),split)
        self.split=split
        rows=read(data.WORK/f'{split}.json')
        self.records=[rows[i] for i in data.gate_indices()] if gate else rows
        self.tokens=[r['token'] for r in self.records]
        assert len(rows)==len(self.dataset) and all(r['index']==i and self.dataset.tokens[i]==r['token'] for i,r in enumerate(rows))
        self.table={r['token']:r for r in data.old_rows(split)}
        files=[data.CACHE/'diagnostic.json',data.CACHE/'gate.json']
        if not gate: files.append(NEW/'full.json')
        for path in files:
            for r in read(path)['records']:
                if r['split']==split:
                    assert r['token'] not in self.table
                    self.table[r['token']]=dict(r,added=path.parent==NEW)
        assert all(t in self.table for r in self.records for t in r['keys'])

    def batch(self,indices):
        rows,ys=[],[]
        for i in indices:
            r=self.records[i]
            token,h,target=self.dataset.record(r['index'])
            assert token==r['token']
            rows.append(dict(r,scope=(self.split,r['log']),ego_status=h[-1]['ego_dynamic_state'],command=h[-1]['driving_command']))
            ys.append(self.dataset.labels(r['index'],torch.from_numpy(target)) if self.split=='train' else torch.from_numpy(target))
        def fetch(key):
            row=self.table[key[1]]
            if row.get('added'):
                return load_new(self.split,row)
            return data.load(self.split,row)
        x,stats=data.assemble(rows,fetch,workers=4)
        if self.split=='val':
            return x,torch.tensor(indices),torch.stack(ys)
        x['keep_history']=torch.rand(len(indices))>=.25
        return x,collate_labels(ys),stats

def path_for(split,row):
    return NEW/split/row['token'][:2]/(row['token']+'.npz')

def load_new(split,row):
    import io,hashlib,numpy as np
    payload=path_for(split,row).read_bytes()
    assert len(payload)==row['bytes'] and hashlib.sha256(payload).hexdigest()==row['sha256']
    with np.load(io.BytesIO(payload),allow_pickle=False) as f:
        return cache.teacher.validate(dict(f)),len(payload)

def dataset(split,gate):
    return Windows(split,gate)

def main():
    rank=int(os.environ['LOCAL_RANK'])
    device,uuid=setup('t',rank)
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    dist.init_process_group('gloo',timeout=timedelta(hours=12))
    tasks=cache.jobs('full')
    assert len(tasks)==45951
    NEW.mkdir(parents=True,exist_ok=True)
    cache.CACHE,cache.file_path=NEW,path_for
    proof=cache.worker('full',tasks[rank::4],rank,4,config('t'),device,dict(uuid=uuid))
    proofs=[None]*4
    dist.all_gather_object(proofs,proof)
    if not rank:
        rows=[]
        for i in range(4):
            part=[json.loads(line) for line in (NEW/f'full_{i}.jsonl').read_text().splitlines()]
            for row,job in zip(part,tasks[i::4],strict=True):
                assert all(row[k]==v for k,v in job.items()) and sha(path_for(row['split'],row))==row['sha256']
            rows.extend(part)
        save(NEW/'full.json',dict(records=rows,devices=proofs,source=sha(data.CACHE/'identity.json')))
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__': main()
