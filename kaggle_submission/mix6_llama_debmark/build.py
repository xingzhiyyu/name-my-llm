from pathlib import Path
import json,ast
D=Path(__file__).resolve().parent
base=D.parent/'peak_0738_readers'
ours=D.parent/'ours_wemm_llama_depth_0735'/'preview-v1'
meta=json.loads((base/'kernel-metadata.json').read_text())
meta.update(id='xingzhiyu111/name-that-llm-mix6-llama-depth-debmark',title='Name That LLM Mix6 Llama Depth DebMark')
meta['dataset_sources'] += ['xingzhiyu111/name-that-llm-'+x for x in ('llama8b-depth-s2','debmark-200k-plus2')]
nb=json.loads((base/'mix6.ipynb').read_text())
s=[''.join(c['source']) for c in nb['cells']]
original=s.copy()
s[0]='# Mix6 · Llama Depth S2 + DebMark Plus2\nTwo stage-one replacements. Llama uses within-group logit centering for its twin vote.\n'+s[0].split('\n',1)[1]
for i in (7,8):
    s[i]=s[i].replace(next(l for l in s[i].splitlines() if 'ALL8V5 =' in l),'')
s[7]=s[7].replace('    first("/kaggle/input/**/deberta_v3_large/meta.json")','')
s[8]=s[8][:s[8].index('    DEB =')]+s[8][s[8].index('    for name, value in dict('):].replace('        DEB=DEB,','')
s[8]+='''
LLAMA_SPEC=dict(name="ll8v5",type="ours_llama_depth",path=BL,w=1.,bs=8,twin=.35,
    adapter=os.path.dirname(first("/kaggle/input/**/name-that-llm-llama8b-depth-s2/head.pt")))
DEB_SPEC=dict(name="deb",type="debmark",w=1.,temp=1.062,
    ckpt=os.path.dirname(first("/kaggle/input/**/name-that-llm-debmark-200k-plus2/marks.pt")))
'''
s[21]=s[21][:s[21].index('        {\n            "name": "ll8v5"')]+'        LLAMA_SPEC,\n'+s[21][s[21].index('        {\n            "name": "n14b_clean"'):]
s[21]=s[21].replace('{"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0}', 'DEB_SPEC')
r=(ours/'ours_runners.py').read_text()
r=r[:r.index('TAU_SIM')] + r[r.index('def log_softmax_np'):r.index('def build_simknn_graph')] + r[r.index('def _merge_lora'):r.index('@torch.inference_mode()\ndef run_ours_mbert')] + r[r.index('@torch.inference_mode()\ndef run_depth'):r.rindex('    centered = center_self_included')]
r=r.replace('spec, texts, labels, sim_graph, log=print','spec, texts, labels, log=print').replace('ours_qdepth','llama_depth')+'    return raw / temp\n'
s[19]=s[19].replace('    sys.exit(0)\nLP =','    if not json.loads(a.models): sys.exit(0)\nLP =')
s[19]=s[19][:s[19].index('def run_enc(spec):')]+'''from depth import run_depth, log_softmax_np
from pathlib import Path

def run_debmark(spec):
    from debmark import predict_deberta_logits
    z=predict_deberta_logits(test.text.values,Path(spec["ckpt"]),LABELS)
    LP[spec["name"]]=log_softmax_np(z/spec["temp"])*spec["w"]

def run_llama(spec):
    z=run_depth(spec,test.text.values,LABELS,log=log)
    LP[spec["name"]]=log_softmax_np(z)*spec["w"]
    if a.adapt_w>0:
        counts=np.bincount(Gte)
        sums=np.zeros((len(counts),18))
        np.add.at(sums,Gte,z)
        centered=z-sums[Gte]/counts[Gte,None]
        LP[spec["name"]+"_twin"]=np.where(counts[Gte,None]>=2,log_softmax_np(centered),0.)*a.adapt_w*spec["w"]*spec["twin"]

RUNNERS={"l24":run_l24,"ours_llama_depth":run_llama,"debmark":run_debmark}
'''+s[19][s[19].index('for spec in specs:'):]
s[19]=s[19].replace('tot = sum(LP.values())','''for name in ("deb","ll8v5","ll8v5_twin"):
    assert LP[name].shape==(len(test),18) and np.isfinite(LP[name]).all()
log("SWAP_OK",len(test))
if a.check_groups: sys.exit(0)
tot = sum(LP.values())''',1)
s[49]=s[49].replace('"--models","[]"','"--models",json.dumps([LLAMA_SPEC,DEB_SPEC]),"--adapt_w","1"')
assert s[19].split('tot = sum(LP.values())')[1:]==original[19].split('tot = sum(LP.values())')[1:]
assert s[21].split('    OUT =')[1:]==original[21].split('    OUT =')[1:] and s[22:49]==original[22:49]
assert 'DEB_SPEC,' in s[21] and 'ALL8V5' not in ''.join(s)
for i,c in enumerate(nb['cells']): c['source']=s[i].splitlines(True)
for name,body in [('depth',r),('debmark',(ours/'debmark.py').read_text())]:
    nb['cells'].insert(19,dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=('%%writefile '+name+'.py\n'+body).splitlines(True)))
for c in nb['cells']:
    if c['cell_type']=='code':
        body=''.join(c['source'])
        if body.startswith('%%writefile'):body=body.split('\n',1)[1]
        ast.parse(body)
        assert 'prompt_id' not in body
(D/'mix6.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
(D/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
