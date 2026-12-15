"""One epoch, 18-way conditional LM, Nanbeige/Nanbeige4-3B-Base."""
import sys
sys.path.insert(0,'deps')
import os, json, time, math
import shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from prepare import verify

DT=torch.bfloat16
R=16
P=8
K=18
SEED=52
BF16=os.getenv('BASE_PRECISION','nf4')=='bf16'
WIDE=os.getenv('ATLAS_WIDE','0')=='1'
TARGETS=('q_proj','k_proj','v_proj','o_proj','down_proj') if WIDE else ('q_proj','v_proj')
BATCH=int(os.getenv('MICRO','16' if BF16 else '2'))
TOKEN_BUDGET=int(os.getenv('TOKEN_BUDGET','1792'))
assert BATCH>0 and 16%BATCH==0

class Route(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base
        self.a=nn.Parameter(torch.randn(R,base.in_features,device='cuda')/math.sqrt(base.in_features))
        self.b=nn.Parameter(torch.zeros(K,base.out_features,R,device='cuda'))

    def forward(self,x):
        z=F.linear(x,self.a.to(x.dtype))
        delta=torch.bmm(z,self.b.index_select(0,self.route).to(x.dtype).transpose(1,2))
        return self.base(x)+2*delta

class Atlas(nn.Module):
    def __init__(self):
        super().__init__()
        options={} if BF16 else dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=DT))
        self.lm=AutoModelForCausalLM.from_pretrained('base',local_files_only=True,
            dtype=DT,device_map={'':0},attn_implementation='sdpa',**options)
        self.lm.requires_grad_(False)
        self.lm.config.use_cache=False
        self.routes=[]
        for layer in self.lm.model.layers:
            for proj in TARGETS:
                parent=layer.mlp if proj=='down_proj' else layer.self_attn
                route=Route(getattr(parent,proj))
                setattr(parent,proj,route)
                self.routes.append(route)
        self.prefix=nn.Parameter(self.lm.get_input_embeddings().weight[1].float().repeat(K,P,1))
        if not BF16:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    def token_loss(self,h,t):
        return F.cross_entropy(self.lm.lm_head(h).float(),t,reduction='none')

    def forward(self,x,n,y):
        # Keep the same route until backward has finished recomputing all layers.
        for m in self.routes:
            m.route=y
        emb=self.lm.get_input_embeddings()(x[:,:-1])
        inputs=torch.cat((self.prefix.index_select(0,y).to(emb.dtype),emb),1)
        h=self.lm.model(inputs_embeds=inputs,use_cache=False).last_hidden_state[:,P-1:]
        active=torch.arange(x.size(1),device=x.device)[None,:]<n[:,None]
        losses=[]
        chunk=384 if BF16 else 128
        for hid,tgt in zip(h[active].split(chunk),x[active].split(chunk)):
            losses.append(checkpoint(self.token_loss,hid,tgt,use_reentrant=False)
                          if self.training else self.token_loss(hid,tgt))
        return h.new_zeros(x.shape,dtype=torch.float32).masked_scatter(active,torch.cat(losses)).sum(1)/n

def batch(data,idx,route=None):
    n=data['n'][idx]
    return tuple(torch.as_tensor(v,dtype=torch.long,device='cuda') for v in
                 (data['x'][idx,:n.max()],n,data['y'][idx] if route is None else route))

def read(name):
    with np.load(name+'.npz') as data:
        return dict(data)

def order(n):
    rng=np.random.default_rng(SEED)
    # Shuffle length-matched minibatches to avoid a length curriculum.
    groups=np.argsort(n+rng.random(len(n))).reshape(-1,BATCH)
    rng.shuffle(groups)
    return groups.reshape(-1,16)

def microbatches(data,group):
    # Preserve the same 16-example mean even when the final slice is short.
    limit=BATCH
    if BF16:
        limit=min(limit,max(1,TOKEN_BUDGET//(int(data['n'][group].max())+P)))
    for pos in range(0,len(group),limit):
        yield group[pos:pos+limit]

@torch.inference_mode()
def score(net,data,rows,authors):
    net.eval()
    ix=np.argsort(data['n'][rows])
    out=np.empty(len(ix))
    stride=min(16,BATCH*2)
    for start in range(0,len(ix),stride):
        ids=ix[start:start+stride]
        out[ids]=-net(*batch(data,rows[ids],authors[ids])).cpu().numpy()
    net.train()
    return out

def backup(*paths):
    if not os.getenv('ATLAS_BACKUP'):
        return
    root=Path(os.environ['ATLAS_BACKUP'])
    for name in paths:
        try:
            temp=root/(name+'.tmp')
            shutil.copyfile(name,temp)
            assert temp.stat().st_size==Path(name).stat().st_size
            temp.replace(root/name)
            print('backup OK',name)
        except (OSError,AssertionError) as error:
            print('backup failed',name,error)

def save(net,opt,step,labels):
    params={k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}
    torch.save(dict(step=step,labels=labels,params=params,optimizer=opt.state_dict(),
                    micro=BATCH,seed=SEED,bf16=BF16,targets=TARGETS),'resume.tmp')
    os.replace('resume.tmp','resume.pt')
    if step in (100,1000,5000,12500):
        torch.save(dict(step=step,labels=labels,params=params,targets=TARGETS),f'adapter_{step}.tmp')
        os.replace(f'adapter_{step}.tmp',f'adapter_{step}.pt')
        backup(f'adapter_{step}.pt','labels.json','train.py','evaluate.py','run_a100.sh')
    if step%2500==0:
        backup('resume.pt')

def main():
    torch.manual_seed(SEED)
    verify('base/model.safetensors','d7a6ede44a91b758b5da0ece5272c740587f0e483ec5d250c451cc6c33d84ad1')
    labels=json.load(open('labels.json'))
    data=read('pool')
    groups=order(data['n'])
    print('pool',len(data['x']),'updates',len(groups),labels)
    net=Atlas()
    net.train()
    params=[p for p in net.parameters() if p.requires_grad]
    print('trainable',sum(p.numel() for p in params),'bf16_base',BF16,'budget',TOKEN_BUDGET,'targets',TARGETS)
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.01,fused=True)
    start=0
    if Path('resume.pt').exists():
        state=torch.load('resume.pt',map_location='cpu',weights_only=True)
        assert state['labels']==labels and state['micro']==BATCH
        assert state.get('bf16',False)==BF16 and state['seed']==SEED
        assert state.get('targets',('q_proj','v_proj'))==TARGETS
        assert set(state['params'])=={k for k,p in net.named_parameters() if p.requires_grad}
        with torch.no_grad():
            for k,v in state['params'].items():
                net.get_parameter(k).copy_(v)
        opt.load_state_dict(state['optimizer'])
        start=state['step']
        del state
    then=time.monotonic()
    for i in range(start,len(groups)):
        step=i+1
        lr=1.5e-4*min(step/125,1)*(.55+.45*math.cos(math.pi*i/len(groups)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total=0
        for idx in microbatches(data,groups[i]):
            loss=net(*batch(data,idx)).sum()/16
            loss.backward()
            total=total+loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,2,5) or step%10==0:
            print(f'step={step}/{len(groups)} loss={total.item():.5f} grad={norm.item():.4f} lr={lr:.2g} peakGB={torch.cuda.max_memory_allocated()/1e9:.2f} rows/s={(step-start)*16/(time.monotonic()-then):.2f}',flush=True)
        if step in (1,10,50) or step%(250 if WIDE else 100)==0 or step==100:
            save(net,opt,step,labels)
        if step in (100,1000,5000,len(groups)):
            from evaluate import evaluate
            evaluate(net,step,labels,score,read,full=step==len(groups))
            if step==len(groups):
                backup('val_ll.npz','cal_ll.npz','metrics.json','train.log')
            else:
                backup(f'quick_{step}.npz')
    print('COMPLETE')

if __name__=='__main__':
    main()
