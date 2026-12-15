import json, gc, numpy as np
DEBERTA_BATCH_SIZE=24
"""Original SentencePiece IDs plus independent linguistic and surface channels."""
import re
import unicodedata
from collections import Counter

import sentencepiece as sp

LEX = {
    'determiner': 'a an the this that these those some any each every all both either neither another other such no',
    'pronoun': 'i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers herself it its itself they them their theirs themselves who whom whose what which',
    'auxiliary': 'am is are was were be been being has have had having do does did doing can could will would shall should may might must',
    'preposition': 'in on at of to for from by with without within into onto over under above below through across around among between before after during until about against as like per via beyond along behind beside toward towards off out up down',
    'connective': 'and or but nor so yet if unless whether because since while although though whereas when whenever where wherever once than then also however therefore thus hence consequently accordingly moreover furthermore nevertheless nonetheless instead otherwise meanwhile likewise similarly conversely alternatively additionally finally ultimately first firstly secondly next lastly despite still plus',
    'stance': 'perhaps maybe probably possibly likely certainly surely definitely apparently seemingly presumably arguably clearly obviously indeed actually really just simply even only especially particularly notably importantly essentially basically generally typically usually often sometimes rarely always never rather quite very almost nearly exactly well yes oh please',
    'negative': 'not nothing nowhere nobody none hardly barely',
}
PHRASES = {
    'connective': ['for example','for instance','in fact','in addition','in contrast','on the other hand',
                   'as a result','that said','even though','in other words','rather than','as well as',
                   'in short','in conclusion','at the same time','on the contrary','after all'],
    'stance': ['of course','at least','in general','i think','it seems','in practice','in particular'],
}
NAMES = ['plain', *LEX, 'contraction']
SURFACE = ['plain','newline','tab','spaces','unusual_space','normalized','unknown','byte']
words = {w:k for k,v in LEX.items() for w in v.split()}
words.update({p:k for k,v in PHRASES.items() for p in v})
pattern = re.compile(r"(?<!\w)(?:" + '|'.join(map(re.escape,sorted(words,key=len,reverse=True))) +
                     r")(?!\w)|n['’]t\b|['’](?:ll|ve|re|d|m|s)\b", re.I)
special = re.compile(r'[\s\u200b\ufeff]+|[^\x00-\x7f]')


def spans(text):
    for m in pattern.finditer(text):
        yield m.start(),m.end(),words.get(m[0].lower(),'contraction')
    for m in special.finditer(text):
        s=m[0]
        if '\n' in s or '\r' in s: tag='newline'
        elif '\t' in s: tag='tab'
        elif s.strip(' ') == '': 
            if len(s)==1 and m.start()>0 and m.end()<len(text): continue
            tag='spaces'
        elif s.isspace() or s[0] in '\u200b\ufeff': tag='unusual_space'
        elif unicodedata.normalize('NFKC',s)!=s: tag='normalized'
        else: continue
        yield m.start(),m.end(),tag


class Marker:
    def __init__(self,path):
        self.sp=sp.SentencePieceProcessor(model_file=str(path))
        assert [self.sp.id_to_piece(i) for i in range(4)]==['[PAD]','[CLS]','[SEP]','[UNK]']

    def encode(self,text):
        if hasattr(self.sp,'encode_as_offset_mapping'):
            enc=self.sp.encode_as_offset_mapping(text)
        else:
            proto=self.sp.encode(text,out_type='immutable_proto')
            enc={'ids':[p.id for p in proto.pieces], 'offsets':[(p.begin,p.end) for p in proto.pieces]}
        lex=bytearray(len(text))
        shape=bytearray(len(text))
        for a,b,k in spans(text):
            arr,names=(lex,NAMES) if k in NAMES else (shape,SURFACE)
            arr[a:b]=bytes([names.index(k)])*(b-a)
        rows=[(1,0,0)]
        end=0
        for i,(a,b) in zip(enc['ids'],enc['offsets']):
            x=max(lex[a:b],default=0)
            y=6 if i==3 else 7 if 4<=i<260 else max(shape[end:b],default=0)
            rows.append((i,x,y))
            end=b
        if len(rows)>511:
            rows=rows[:383]+rows[-128:]
        rows.append((2,0,max(shape[end:],default=0)))
        return rows, len(enc['ids'])>510



import shutil
from pathlib import Path
import torch
from torch import nn
from transformers import DebertaV2ForSequenceClassification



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



def predict_deberta_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch_size = DEBERTA_BATCH_SIZE if device.type != "cpu" else 8
    labels = json.loads((model_dir/'settings.json').read_text())['labels']
    cfg = json.loads((model_dir/'config.json').read_text())
    assert labels == [cfg['id2label'][str(i)] for i in range(18)]
    assert set(labels)==set(target_classes)
    perm = [labels.index(c) for c in target_classes]
    tokenizer = Marker(model_dir/'spm.model')
    model = Classifier(model_dir,labels).to(device=device,dtype=dtype).eval()
    order = np.argsort([len(t) for t in texts], kind='stable')
    logits = np.zeros((len(texts),18),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            idx = order[start:start+batch_size]
            seqs = [torch.tensor(tokenizer.encode(texts[i])[0],dtype=torch.long) for i in idx]
            width=(max(map(len,seqs))+7)//8*8
            features=torch.zeros(len(idx),width,3,dtype=torch.long)
            for k,seq in enumerate(seqs):
                features[k,:len(seq)]=seq
            logits[idx] = model(features.to(device)).float().cpu().numpy()[:,perm]
    assert np.isfinite(logits).all()
    print('DebMark Plus2 s1_12500',logits.shape,flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logits


