from pathlib import Path
import ast,json
D=Path(__file__).resolve().parent
src=D.parent/'mix6_wemm_llama_debmark'
meta=json.loads((src/'kernel-metadata.json').read_text())
meta.update(id='xingzhiyu111/name-that-llm-mix6-wemm-dual-depth',title='Name That LLM Mix6 WeMM Dual Depth')
meta['dataset_sources'].append('xingzhiyu111/name-that-llm-qwen8b-depth-s2')
meta['model_sources']=[x.replace('qwen-3/transformers/8b-base/','qwen-3/transformers/8b/') for x in meta['model_sources']]
nb=json.loads((src/'mix6.ipynb').read_text())
s=[''.join(c['source']) for c in nb['cells']]
original=s.copy()
s[0]=s[0].replace('Llama Depth S2','Qwen3 + Llama Depth S2').replace('Two further','Three further').replace('Llama uses','Both depth models use')+'\nThe Qwen Gaussian branch uses the normalized 4096-d pooled Depth features.\n'
def change(i,a,b):
    assert s[i].count(a)==1,(i,a)
    s[i]=s[i].replace(a,b)
change(7,'qwen-3/Transformers/8b-base/','qwen-3/Transformers/8b/')
for i in (7,8):
    change(i,'model_dir("/qwen-3/", "/8b-base/")','model_dir("/qwen-3/", "/8b/")')
    change(i,next(l for l in s[i].splitlines() if 'AQ8V5 =' in l),'')
s[8]+='''
QDEPTH_SPEC=dict(name="qdepth",type="ours_qdepth",path=B8,w=2.,bs=8,temp=1.15,twin=.35,gauss=.44,
    adapter=os.path.dirname(first("/kaggle/input/**/name-that-llm-qwen8b-depth-s2/head.pt")))
'''
s[24]=s[24][:s[24].index('        {\n            "name": "q8v5"')]+'        QDEPTH_SPEC,\n'+s[24][s[24].index('        LLAMA_SPEC,'):]
change(52,'[LLAMA_SPEC,DEB_SPEC]','[QDEPTH_SPEC,LLAMA_SPEC,DEB_SPEC]')
change(21,'    logits = np.zeros((len(texts), len(m_labels)), dtype=np.float32)','''    export_features = spec["type"]=="ours_qdepth"
    logits = np.zeros((len(texts), len(m_labels)+(width if export_features else 0)), dtype=np.float32)''')
change(21,'        return out.float().cpu().numpy()','''        if export_features:
            out=torch.cat([out,F.normalize(pooled,dim=-1)],dim=1)
        return out.float().cpu().numpy()''')
change(21,'    return raw / temp','''    if export_features:
        features=logits[:,len(m_labels):].copy()
        assert features.shape==(len(texts),4096) and np.isfinite(features).all()
        assert np.allclose(np.linalg.norm(features,axis=1),1.,atol=.002)
        return raw/temp,features
    return raw/temp''')
change(21,'Invalid llama_depth logits','Invalid depth logits')
change(22,'''        plain, cent, (Zte_g, Ztr_g) = l24_predict(
            spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values
        )''','''        ref=np.arange(len(train))
        if spec["type"]=="ours_qdepth":
            if a.check_groups:
                # Sample whole inferred clusters for the GPU preview.
                groups,counts=np.unique(Gtr,return_counts=True)
                selected=groups[np.argsort(-counts)]
                n=np.searchsorted(np.cumsum(counts[np.argsort(-counts)]),256)+1
                ref=np.flatnonzero(np.isin(Gtr,selected[:n]))
                assert len(ref)-len(np.unique(Gtr[ref]))>=32
            texts=np.concatenate([test.text.values,train.text.values[ref]])
            z,features=run_depth(spec,texts,LABELS,log=log)
            Zte_g,Ztr_g=features[:len(test)],features[len(test):]
            z=z[:len(test)]
            plain=log_softmax_np(z)
            cnt=np.bincount(Gte)
            sums=np.zeros((len(cnt),18))
            np.add.at(sums,Gte,z)
            cent=log_softmax_np(z-sums[Gte]/cnt[Gte,None])
            log("QDEPTH_FEATURES_OK",Zte_g.shape,Ztr_g.shape)
        else:
            plain, cent, (Zte_g, Ztr_g) = l24_predict(
                spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values
            )''')
change(22,'''            Ztr_g,
            y,
            Gtr,''','''            Ztr_g,
            y[ref],
            Gtr[ref],''')
change(22,'RUNNERS={"l24":run_l24,','RUNNERS={"ours_qdepth":run_l24,"l24":run_l24,')
change(22,'for name in ("deb","ll8v5","ll8v5_twin"):','for name in ("deb","ll8v5","ll8v5_twin","qdepth","qdepth_twin","qdepth_gauss"):')
assert s[22].split('with np.load(a.wemm_cache')[1]==original[22].split('with np.load(a.wemm_cache')[1]
assert s[25:52]==original[25:52] and s[24].split('    OUT =')[1:]==original[24].split('    OUT =')[1:]
assert 'AQ8V5' not in ''.join(s)
for j,c in enumerate(nb['cells']):
    c['source']=s[j].splitlines(True)
    if c['cell_type']=='code':
        body=s[j]
        if body.startswith('%%writefile'):body=body.split('\n',1)[1]
        ast.parse(body)
        assert 'prompt_id' not in body
(D/'mix6.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
(D/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
