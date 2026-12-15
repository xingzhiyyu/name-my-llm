"""Inference from a saved dual head. Input columns id,text. No label or prompt required."""
import argparse,json
from pathlib import Path
import pandas as pd
import torch
from safetensors.torch import load_file
from model import Dual,prepare,combine
from dataset import encode,groups
from train import microbatches

@torch.inference_mode()
def predict(args):
    folder=Path(args.weights).parent
    settings=json.loads((folder/'settings.json').read_text())
    labels=settings['labels']
    device=torch.device('cuda' if torch.cuda.is_available() and not settings['tiny'] else 'cpu')
    net=Dual(tiny=settings['tiny'],pretrained=False)
    net.load_state_dict(load_file(args.weights))
    net.eval().to(device)
    frame=pd.read_csv(args.csv,usecols=['id','text'],dtype={'id':str},keep_default_na=False)
    assert len(frame) and frame.id.is_unique
    texts=frame.text.tolist()
    x,lens=encode(texts)
    xs=x.split(lens)
    z=torch.full((len(texts),18),float('nan'))
    for batch in microbatches(groups(texts),lens,2304):
        ix,b,A,e=prepare(xs,batch,device)
        with torch.autocast(device.type,dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16,enabled=device.type=='cuda'):
            plain,center=net(b,A)
        z[ix]=combine(plain,center,e,settings['share']).cpu()
    assert z.isfinite().all()
    pred=frame[['id']].copy()
    pred['model']=[labels[j] for j in z.argmax(1).tolist()]
    pred.to_parquet(args.output,index=False)
    print('Wrote',len(pred),'rows to',args.output)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv')
    p.add_argument('--weights',default='run/best_s2.safetensors')
    p.add_argument('--output',default='predictions.parquet')
    predict(p.parse_args())
