from pathlib import Path
import ast,json
D=Path(__file__).resolve().parent
src=D.parent/'mix6_llama_debmark'
ours=D.parent/'ours_wemm_llama_depth_0735'/'preview-v1'
meta=json.loads((src/'kernel-metadata.json').read_text())
meta.update(id='xingzhiyu111/name-that-llm-mix6-wemm-llama-debmark',title='Name That LLM Mix6 WeMM Llama DebMark')
meta['dataset_sources'].append('xingzhiyu111/name-that-llm-wemm9-int8-s2')
meta['model_sources'].append('dangkhoa2016/tencent-wemm-embedding-9b/transformers/default/1')
nb=json.loads((src/'mix6.ipynb').read_text())
s=[''.join(c['source']) for c in nb['cells']]
original=s.copy()
s[0]=s[0].replace('Mix6 ·','Mix6 · WeMM INT8 S2 +').replace('Two stage-one replacements.', 'WeMM replaces the Native classification vote at 40%. Frozen Qwen grouping stays. Two further stage-one replacements.')
s[8]+='''
WEMM_BASE=model_dir("/tencent-wemm-embedding-9b/")
WEMM_ADAPTER=os.path.dirname(first("/kaggle/input/**/name-that-llm-wemm9-int8-s2/adapter.pt"))
os.makedirs("/kaggle/temp",exist_ok=True)
WEMM_CACHE="/kaggle/temp/wemm_scores.npz"
'''
w=(ours/'wemm_worker.py').read_text()
w=w[:w.index('    # The B projections')]+w[w.index('    model.restore'):]
w='\n'.join(l for l in w.splitlines() if 'train_xs' not in l and 'train = pd' not in l).replace(",'reference',len(train_xs)",'').replace(", 'reference',len(train_xs)",'').replace('query=vectors[:len(xs)], reference=vectors[len(xs):], ','')+'\n'
w=w.replace('WeMM text grouping from the frozen base, then author scores from the S2 adapter.', 'Author scores from the WeMM S2 adapter.')
assert 'train_xs' not in w and 'vectors' not in w
s[12]='%%writefile wemm_model.py\n'+(ours/'wemm_model.py').read_text()
i=21
assert s[i].startswith('%%writefile infer.py')
s[i]=s[i].replace('p.add_argument("--native_dir", default="")','p.add_argument("--wemm_cache", default="")')
s[i]=s[i].replace('log("SWAP_OK",len(test))','''with np.load(a.wemm_cache,allow_pickle=False) as z:
    assert z['ids'].tolist()==test.id.tolist()
    names=z['labels'].tolist()
    assert sorted(names)==sorted(LABELS)
    raw=z['logits'][:,[names.index(l) for l in LABELS]].astype(np.float64)
assert raw.shape==(len(test),18) and np.isfinite(raw).all()
counts=np.bincount(Gte)
sums=np.zeros((len(counts),18))
np.add.at(sums,Gte,raw)
wc=raw-sums[Gte]/counts[Gte,None]
wemm_lp=log_softmax_np(np.where(counts[Gte,None]>=2,.5*(raw+wc),raw))
assert np.allclose(np.exp(wemm_lp).sum(1),1)
log("WEMM_VOTE_OK",len(test))
log("SWAP_OK",len(test))''')
s[i]=s[i][:s[i].index('def native_stage(P):')]+'''assert a.native_share==.40
agreement=float((wemm_lp.argmax(1)==P.argmax(1)).mean())
log("WeMM S2 agreement",agreement)
if len(test)>=100 and agreement<a.native_min_agree:
    raise RuntimeError("WeMM agreement too low")
mixed=rowsoftmax((1-a.native_share)*np.log(np.maximum(P,1e-15))+a.native_share*wemm_lp)
probs=rowsoftmax(decide_scores(mixed))
assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
write_pred(probs.argmax(1),"final blend with WeMM S2")
save_final_logits(np.log(np.maximum(probs,1e-15)))
'''
s[23]='''subprocess.run([sys.executable,"-u","wemm_worker.py","--base",WEMM_BASE,
    "--adapter",WEMM_ADAPTER,"--data",DATA,"--out",WEMM_CACHE],
    check=True,env=dict(os.environ,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))
'''+s[23]
s[23]=s[23][:s[23].index('        "--native_dir",')]+'''        "--wemm_cache", WEMM_CACHE,
        "--native_share", "0.40",
'''+s[23][s[23].index('        "--group_embed_base",'):]
s[51]=s[51].replace('"--models",json.dumps','"--wemm_cache", WEMM_CACHE,"--models",json.dumps')
assert 'WEMM_CACHE' in s[51]
assert s[24:51]==original[24:51]
for x in (s[i],original[i]):
    assert x[x.index('tot = sum(LP.values())'):x.index('def native_stage(' if 'def native_stage(' in x else 'assert a.native_share==')].strip()==original[i].split('def native_stage(')[0].split('log("SWAP_OK",len(test))')[1].split('sys.exit(0)')[1].strip()
for j,c in enumerate(nb['cells']): c['source']=s[j].splitlines(True)
nb['cells'].insert(13,dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=('%%writefile wemm_worker.py\n'+w).splitlines(True)))
for c in nb['cells']:
    if c['cell_type']=='code':
        body=''.join(c['source'])
        if body.startswith('%%writefile'):body=body.split('\n',1)[1]
        ast.parse(body)
        assert 'prompt_id' not in body
(D/'mix6.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
(D/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
