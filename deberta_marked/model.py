import shutil
from pathlib import Path
import torch
from torch import nn
from transformers import DebertaV2ForSequenceClassification
from marks import NAMES, SURFACE


class Classifier(nn.Module):
    def __init__(self,base,labels):
        super().__init__()
        self.base=Path(base)
        self.net=DebertaV2ForSequenceClassification.from_pretrained(
            base,local_files_only=True,id2label=dict(enumerate(labels)),
            label2id={name:i for i,name in enumerate(labels)})
        self.net.deberta.embeddings.word_embeddings.requires_grad_(False)
        width=self.net.config.hidden_size
        self.lex=nn.Embedding(len(NAMES),width,padding_idx=0)
        self.surface=nn.Embedding(len(SURFACE),width,padding_idx=0)
        nn.init.zeros_(self.lex.weight)
        nn.init.zeros_(self.surface.weight)
        if (self.base/'marks.pt').exists():
            self.load_marks()

    def load_marks(self):
        state=torch.load(self.base/'marks.pt',weights_only=True,map_location='cpu')
        assert state['names']==NAMES and state['surface']==SURFACE
        self.lex.load_state_dict(state['lex'])
        self.surface.load_state_dict(state['shape'])

    def forward(self,features):
        ids,x,y=features.unbind(-1)
        emb=self.net.deberta.embeddings.word_embeddings(ids)+self.lex(x)+self.surface(y)
        return self.net(inputs_embeds=emb,attention_mask=ids.ne(0).long()).logits

    def save(self,dst):
        self.net.save_pretrained(dst)
        shutil.copyfile(self.base/'spm.model',dst/'spm.model')
        torch.save(dict(names=NAMES,surface=SURFACE,lex=self.lex.state_dict(),
                        shape=self.surface.state_dict()),dst/'marks.pt')
        for file in ('marks.py','model.py'):
            shutil.copyfile(Path(__file__).with_name(file),dst/file)
