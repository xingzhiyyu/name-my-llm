"""Two independently trainable author heads on marked mean-pooled DeBERTa features."""
import torch
from torch import nn
# This text model does not use optional vision, audio or Transformer Engine plugins.
import sys
sys.modules.setdefault("transformer_engine",None)
import transformers.utils.import_utils as imports
imports._torchvision_available=False
imports._librosa_available=False
from transformers import DebertaV2Config, DebertaV2Model
from marks import NAMES,SURFACE

class Dual(nn.Module):
    def __init__(self,tiny=False,pretrained=True):
        super().__init__()
        cfg=DebertaV2Config.from_pretrained('base',local_files_only=True)
        if tiny:
            cfg.hidden_size=32
            cfg.num_attention_heads=4
            cfg.intermediate_size=64
            cfg.num_hidden_layers=1
        self.enc=DebertaV2Model(cfg)
        if pretrained and not tiny:
            src=torch.load('base/pytorch_model.bin',weights_only=True,map_location='cpu')
            state={k[8:]:v for k,v in src.items() if k.startswith('deberta.')}
            # Microsoft supplies absolute positions but position_biased_input is false.
            if not cfg.position_biased_input:state.pop('embeddings.position_embeddings.weight',None)
            self.enc.load_state_dict(state,strict=True)
            del state,src
        h=cfg.hidden_size
        self.lex=nn.Embedding(len(NAMES),h,padding_idx=0)
        self.style=nn.Embedding(len(SURFACE),h,padding_idx=0)
        for m in [self.lex,self.style]:nn.init.zeros_(m.weight)
        self.drop=nn.Dropout(.1)
        self.plain=nn.Linear(h,18)
        self.center=nn.Linear(h,18)
        for m in [self.plain,self.center]:
            nn.init.normal_(m.weight,std=.02)
            nn.init.zeros_(m.bias)

    def features(self,x):
        ids,lex,style=x.unbind(-1)
        mask=ids.ne(0)
        emb=self.enc.embeddings.word_embeddings(ids)+self.lex(lex)+self.style(style)
        h=self.enc(inputs_embeds=emb,attention_mask=mask.long()).last_hidden_state
        return (h.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)

    def forward(self,x,A):
        h=self.features(x)
        with torch.autocast(h.device.type,enabled=False):
            return self.plain(self.drop(h)),self.center(self.drop(h-A@h))

def prepare(xs,groups,device):
    ix=[j for g in groups for j in g]
    packed=nn.utils.rnn.pad_sequence([xs[j] for j in ix],batch_first=True).long()
    A=torch.zeros(len(ix),len(ix))
    pos=0
    for g in groups:
        s=len(g)
        A[pos:pos+s,pos:pos+s]=1/s
        pos+=s
    ok=A.diag()<1
    return ix,packed.to(device),A.to(device),ok.to(device)

def combine(z,c,eligible,share=.35):
    return torch.where(eligible[:,None],(1-share)*z+share*c,z)
