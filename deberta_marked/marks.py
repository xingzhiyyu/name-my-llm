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
        enc=self.sp.encode_as_offset_mapping(text)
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


def encode(rows, marker, labels):
    import torch
    xs=[]
    counts=Counter()
    for j,r in enumerate(rows,1):
        seq,cut=marker.encode(r['text'])
        counts.update({NAMES[x] for _,x,_ in seq if x})
        counts.update({SURFACE[y] for _,_,y in seq if y})
        counts['truncated']+=cut
        xs.append(torch.tensor(seq,dtype=torch.int32))
        if j%25000==0: print('encoded',j,flush=True)
    print('marked rows',len(rows),dict(counts),flush=True)
    return xs,torch.tensor([labels.index(r['model']) for r in rows])
