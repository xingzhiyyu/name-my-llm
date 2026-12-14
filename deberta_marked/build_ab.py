"""Single-variable B against Kaggle submission 59764446."""
from pathlib import Path
import ast,json
here=Path(__file__).resolve().parent
base=here.parent/'kaggle_submission'
a=base/'six_model_mbert_qrocm_pb115_mix_kernel'
b=base/'six_model_debmark_plus2_ab_kernel'
b.mkdir(exist_ok=True)
meta=json.loads((a/'kernel-metadata.json').read_text())
nb=json.loads((a/meta['code_file']).read_text())
old='name-that-llm-deberta-pool120k-weights'
new='name-that-llm-debmark-200k-plus2'
meta['dataset_sources']=[s.replace(old,new) for s in meta['dataset_sources']]
meta.update(id='xingzhiyu111/name-that-llm-6mod-debmark-plus2-ab',title='Name That LLM 6Mod DebMark Plus2 AB',code_file='six_model_debmark_plus2_ab.ipynb')
c=nb['cells'][2]
s=''.join(c['source'])
first=s.index('def predict_deberta_logits(')
last=s.index('def predict_modernbert_logits(')
marks=(here/'marks.py').read_text().split('def encode(rows,')[0]
marks=marks.replace('        enc=self.sp.encode_as_offset_mapping(text)', '''        if hasattr(self.sp,'encode_as_offset_mapping'):
            enc=self.sp.encode_as_offset_mapping(text)
        else:
            proto=self.sp.encode(text,out_type='immutable_proto')
            enc={'ids':[p.id for p in proto.pieces], 'offsets':[(p.begin,p.end) for p in proto.pieces]}''')
model=(here/'model.py').read_text().split('    def save(')[0].replace('from marks import NAMES, SURFACE','')
predict='''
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


'''
code=(s[:first]+marks+'\n'+model+'\n'+predict+s[last:]).replace(old,new).replace('DeBERTa 120k logits','DeBERTa Plus2 logits').replace('DeBERTa-v3-base 120k','DeBERTa-v3-base marked 200k Plus2')
def funcs(text):
    return {f.name:ast.dump(f) for f in ast.parse(text.split('\n',1)[1]).body if isinstance(f,ast.FunctionDef)}
before,after=funcs(s),funcs(code)
print({k for k in before if before[k]!=after[k]}); assert {k for k in before if before[k]!=after[k]}=={'predict_deberta_logits','main','find_input_file'}
assert new in code
c['source']=code.splitlines(True)
nb['cells'][0]['source']=['# B · Six-model PB115 with DeBERTa marked 200k +2\n','Control: Kaggle 59764446. Only the DeBERTa branch changes.']
(b/meta['code_file']).write_text(json.dumps(nb,ensure_ascii=False,indent=1))
(b/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
print('Verified fixed fusion and post-processing',b)
