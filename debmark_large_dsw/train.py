import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from dataset import get,validate,CAP
from model import Dual,prepare,combine
from marks import NAMES,SURFACE
from fetch import fetch,digest

def atomic(path,write):
    tmp=path.with_suffix(path.suffix+'.part')
    write(tmp)
    os.replace(tmp,path)

def record(path,obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2)))

def microbatches(groups,lens,tokens):
    buf=[];size=width=0
    for group in groups:
        w=max(lens[i] for i in group)
        if buf and max(w,width)*(size+len(group))>tokens:
            yield buf
            buf=[];size=width=0
        buf.append(group)
        size+=len(group)
        width=max(width,w)
    if buf:yield buf

def plan(data,bs,seed):
    # Keep groups intact at the microbatch and optimizer boundaries.
    rand=random.Random(seed)
    order=list(data['groups'])
    rand.shuffle(order)
    lens=data['lens']
    steps=[]
    buf=[];n=0
    for group in order:
        buf.append(group)
        n+=len(group)
        if n>=bs:
            steps.append(sorted(buf,key=lambda g:max(lens[i] for i in g)))
            buf=[];n=0
    if buf:
        if steps and n<bs/2:steps[-1].extend(buf)
        else:steps.append(buf)
    return steps

def scores(z,y):
    ok=z.argmax(1).eq(y)
    return dict(ba=float(torch.stack([ok[y==j].float().mean() for j in y.unique()]).mean()),
                correct=int(ok.sum()),loss=float(F.cross_entropy(z,y)))

@torch.inference_mode()
def evaluate(model,data,device,amp,tokens,share):
    model.eval()
    y=data['y']
    z=torch.full((len(y),18),float('nan'))
    c=torch.full_like(z,float('nan'))
    eligible=torch.zeros(len(y),dtype=torch.bool)
    for batch in microbatches(data['groups'],data['lens'],tokens):
        ix,x,a,ok=prepare(data['xs'],batch,device)
        with torch.autocast(device.type,dtype=amp,enabled=device.type=='cuda'):
            p,r=model(x,a)
        z[ix],c[ix],eligible[ix]=p.cpu(),r.cpu(),ok.cpu()
    assert z.isfinite().all() and c.isfinite().all()
    f=combine(z,c,eligible,share)
    model.train()
    return dict(plain=scores(z,y),mixed=scores(f,y),eligible=int(eligible.sum())),dict(
        plain=z.numpy(),centered=c.numpy(),eligible=eligible.numpy(),logits=f.numpy(),
        ids=np.asarray(data['ids']),y=y.numpy())

def main(args):
    tiny=args.test
    bench=args.benchmark
    if tiny:torch.set_num_threads(2)
    device=torch.device('cpu' if tiny else 'cuda')
    if not tiny:
        if not torch.cuda.is_available():raise RuntimeError('Select a GPU instance first')
        fetch()
        print('GPU',torch.cuda.get_device_name(0),'GiB',round(torch.cuda.get_device_properties(0).total_memory/2**30,1))
    amp=torch.bfloat16 if not tiny and torch.cuda.is_bf16_supported() else torch.float16
    print('Precision','CPU FP32' if tiny else str(amp),'tokens',args.tokens)
    assert args.tokens>=CAP*384 and args.epochs>=1 and args.official>=1 and 0<=args.share<=1
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    labels=validate()
    out=Path(args.out or ('run_test' if tiny else 'run_benchmark' if bench else 'run'))
    out.mkdir(exist_ok=True,parents=True)
    settings=dict(labels=labels,base='microsoft/deberta-v3-large',tiny=tiny,benchmark=bench,
        max_len=384,lex=NAMES,style=SURFACE,share=args.share,center_loss=.5,group_cap=CAP,
        epochs=args.epochs,official=args.official,seed=42,freeze_words=args.freeze_words,
        stage1_lr=1.5e-5,stage2_lr=1.e-5,head_lr=[.001,.0005],target_batch=[32,16],
        code={p:digest(Path(p)) for p in ['train.py','dataset.py','marks.py','model.py','data/files.json']})
    config=out/'settings.json'
    settings=json.loads(json.dumps(settings))
    if config.exists():
        if json.loads(config.read_text())!=settings:raise RuntimeError('Settings changed. Select another --out directory.')
    else:record(config,settings)
    done=out/'done.json'
    if done.exists():
        print('Already completed',done.read_text())
        return
    valid=get(2,labels,64 if tiny else 0)
    net=Dual(tiny=tiny).to(device)
    if args.freeze_words:net.enc.embeddings.word_embeddings.requires_grad_(False)
    if not tiny and not args.no_checkpointing:net.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    print('Trainable',sum(p.numel() for p in net.parameters() if p.requires_grad))
    resume=out/'resume.pt'
    saved=torch.load(resume,map_location='cpu',weights_only=True) if resume.exists() else None
    best={}
    start_stage=1
    if saved:
        assert saved['settings']==settings
        net.load_state_dict(saved.pop('model'))
        best=saved['best']
        start_stage=saved['stage']
        print('Restored stage',start_stage,'step',saved['step'])
    for stage in range(start_stage,3):
        if stage==2 and saved is None:
            net.load_state_dict(load_file(str(out/'best_s1.safetensors')))
        data=get(stage-1,labels,96 if tiny else 512 if bench else 0)
        bs=settings['target_batch'][stage-1]
        epochs=args.epochs if stage==1 else args.official
        steps=[b for ep in range(epochs) for b in plan(data,bs,42+ep)]
        if bench:steps=sorted(steps,key=lambda b:max(data['lens'][i] for g in b for i in g),reverse=True)[:6]
        total=len(steps)
        enc=[p for p in net.enc.parameters() if p.requires_grad]
        rest=[p for n,p in net.named_parameters() if not n.startswith('enc.')]
        opt=torch.optim.AdamW([{'params':enc},{'params':rest}],weight_decay=.01,fused=not tiny)
        scaler=torch.amp.GradScaler('cuda',enabled=not tiny and amp==torch.float16,init_scale=1024)
        first=0
        if saved:
            first=saved['step']
            assert saved['total']==total
            opt.load_state_dict(saved.pop('optimizer'))
            scaler.load_state_dict(saved['scaler'])
            torch.set_rng_state(saved['cpu'])
            if not tiny:torch.cuda.set_rng_state(saved['gpu'])
            saved=None
        net.train()
        tic=time.monotonic()
        warm=max(1,int(total*.05))
        for step,chunk in enumerate(steps[first:],first+1):
            ratio=min(1.,step/warm)*(.55+.45*math.cos(math.pi*max(0,step-warm)/max(1,total-warm)))
            for g,peak in zip(opt.param_groups,(settings[f'stage{stage}_lr'],settings['head_lr'][stage-1])):
                g['lr']=peak*ratio
            n=sum(map(len,chunk))
            ng=sum(len(g) for g in chunk if len(g)>1)
            opt.zero_grad(set_to_none=True)
            loss_sum=torch.zeros((),device=device)
            for batch in microbatches(chunk,data['lens'],args.tokens):
                ix,x,A,ok=prepare(data['xs'],batch,device)
                y=data['y'][ix].to(device)
                with torch.autocast(device.type,dtype=amp,enabled=not tiny):
                    p,c=net(x,A)
                    loss=F.cross_entropy(p,y,reduction='sum')/n
                    if ng:
                        rel=F.cross_entropy(c,y,reduction='none')
                        loss=loss+.5*(rel*ok).sum()/ng
                scaler.scale(loss).backward()
                loss_sum+=loss.detach()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=not scaler.is_enabled())
            old_scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()<old_scale:
                print('FP16 overflow, skipped update',step,'scale',scaler.get_scale())
                if scaler.get_scale()<.01:raise FloatingPointError('Persistent FP16 overflow')
            if step<=first+3 or step%20==0 or step==total or bench:
                peak=torch.cuda.max_memory_allocated()/2**30 if not tiny else 0
                print(f'stage={stage} step={step}/{total} rows={n} centered={ng} loss={loss_sum.item():.4f} peakGiB={peak:.2f} sec/step={(time.monotonic()-tic)/(step-first):.3f}',flush=True)
            check=step==total or (not bench and step%(1250 if stage==1 else max(1,round(total/epochs)))==0)
            if check:
                name=f's{stage}_{step:05d}'
                metrics,logits=evaluate(net,valid,device,amp,args.tokens,args.share)
                metrics.update(name=name)
                print(json.dumps(metrics),flush=True)
                with (out/'metrics.jsonl').open('a') as f:print(json.dumps(metrics),file=f)
                np.savez_compressed(out/(name+'.npz'),**logits,classes=labels)
                m=metrics['mixed']
                rank=[m['ba'],-m['loss']]
                if stage not in best or rank>best[stage]['rank']:
                    best[stage]=dict(rank=rank,metrics=metrics)
                    atomic(out/f'best_s{stage}.safetensors',lambda p:save_file(net.state_dict(),str(p)))
                    record(out/f'best_s{stage}.json',metrics)
            stop=args.stop_after==step and stage==1
            if not bench and (check or step%250==0 or step==50 or stop):
                payload=dict(settings=settings,model=net.state_dict(),optimizer=opt.state_dict(),best=best,
                    scaler=scaler.state_dict(),stage=stage,step=step,total=total,cpu=torch.get_rng_state(),
                    gpu=None if tiny else torch.cuda.get_rng_state())
                atomic(resume,lambda p:torch.save(payload,p))
                del payload
                record(out/'progress.json',dict(stage=stage,step=step,total=total))
                if stop:
                    print('Paused after checkpoint')
                    return
        del opt,steps,data
        if bench:break
    record(done,best)
    print('DONE',done)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--test',action='store_true')
    modes.add_argument('--benchmark',action='store_true')
    p.add_argument('--out')
    p.add_argument('--tokens',type=int,default=int(os.getenv('TOKENS',3072)))
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--official',type=int,default=3)
    p.add_argument('--share',type=float,default=.35)
    p.add_argument('--freeze-words',action='store_true')
    p.add_argument('--no-checkpointing',action='store_true')
    p.add_argument('--stop-after',type=int)
    main(p.parse_args())
