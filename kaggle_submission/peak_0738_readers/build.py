"""Private V4 reader run with text-only groups and a GPU preflight."""
import ast, json, textwrap
from pathlib import Path
D=Path(__file__).resolve().parent
meta=json.loads((D/'v4/kernel-metadata.json').read_text())
nb=json.loads((D/'v4'/meta['code_file']).read_text())
src=[''.join(c['source']) for c in nb['cells']]
assert len(src)==72 and 'MIX_FROM = 6' in src[2] and 'n_exact=5,' in src[26]
assert 'USE_KIMI = True' in src[2] and 'USE_ATLAS = True' in src[2]
meta={k:v for k,v in meta.items() if k not in ('id_no','docker_image','keywords')}
meta.update(id='xingzhiyu111/name-that-llm-mix6-kimi-native-atlas',
            title='Name That LLM Mix6 Kimi Native ATLAS',
            code_file='mix6.ipynb',is_private=True,enable_internet=False,enable_gpu=True)
meta['model_sources']=[s.lower() for s in meta['model_sources']]
assert sum(len(meta[k]) for k in ('competition_sources','dataset_sources','model_sources','kernel_sources'))==35
nb['metadata'].pop('kaggle',None)
def change(i,old,new):
    assert src[i].count(old)==1,(i,old)
    src[i]=src[i].replace(old,new)
src[0]='''# Mix6 · Native Qwen + Kimi + ATLAS
Based on [banany338 V4](https://www.kaggle.com/code/banany338/name-that-llm-0-738-explained-readers-glm-kimi/versions/4), via Kirill Tymchishin and evgendvorkin. See credits below.
Use Qwen text vectors to infer groups separately on the training and query sides. No prompt identifiers enter the models. Groups of size 2–5 use exact inference, and 6–18 use equal parts exact and approximate.
The public preview checks mounts, the actual Qwen embedding pass, grouping and the subset solver. The competition rerun executes the full readers.
'''
# Run the original path discovery without copying the multi-GB bases on preview.
setup=src[12].split('    LB_ROOT =',1)[0].split('if not FAST_COMMIT:\n',1)[1]
src[11]+='\nelse:\n    PB115_DIR = str(KaggleInputs.check())\n'+setup+'''
    first("/kaggle/input/**/ntl666-cache-parts.json")
    first("/kaggle/input/**/deberta_v3_large/meta.json")
    first("/kaggle/input/**/ntl-bin/ntl-segrun")
    print("MIX6_ASSETS_OK",flush=True)
'''
change(9,'ids.append(x if x[-1] == eos else x + [eos])','ids.append(x if x and x[-1] == eos else x + [eos])')
change(9,'                torch.cuda.empty_cache()', '''                if len(idx)==1:
                    raise
                torch.cuda.empty_cache()''')
change(26,'p = argparse.ArgumentParser()', '''p = argparse.ArgumentParser()
p.add_argument("--check_groups",action="store_true")''')
change(26,'train = pd.read_csv(os.path.join(a.data, "train.csv"))','train = pd.read_csv(os.path.join(a.data, "train.csv"),usecols=["text","model"])')
change(26,'Gtr = train.prompt_id.values','Gtr = None')
change(26,'        gcmd = [','''        # Encode both text collections once, then build independent similarity matrices.
        joint_csv = os.path.join(a.group_work,"group_text.csv")
        pd.concat([test[["text"]],train[["text"]]],ignore_index=True).to_csv(joint_csv,index=False)
        gcmd = [''')
change(26,'            os.path.join(a.data, "test.csv"),','            joint_csv,')
change(26,'        assert gcode == 0 and E_q.shape[0] == len(test) and np.isfinite(E_q).all()', '''        assert gcode == 0 and E_q.shape[0] == len(test)+len(train) and np.isfinite(E_q).all()
        E_q,E_train = E_q[:len(test)],E_q[len(test):]
        assert np.allclose(np.linalg.norm(E_train,axis=1),1,atol=.002)
        Gtr = capped_agglo(E_train @ E_train.T,18,a.group_sim)
        del E_train
        log("MIX6_TRAIN_GROUPS",len(train),len(np.unique(Gtr)))''')
change(26,'        log("QWEN GROUPS SKIPPED, keeping the TF-IDF groups:", repr(_e))','''        if a.check_groups:
            raise
        log("QWEN GROUPS SKIPPED, keeping the TF-IDF groups:", repr(_e))
if Gtr is None or len(train)-len(np.unique(Gtr))<32:
    Xtr=TfidfVectorizer(sublinear_tf=True,stop_words="english",min_df=2,max_df=.05).fit_transform(train.text.values)
    Gtr=capped_agglo((Xtr@Xtr.T).toarray(),18,a.adapt_thr)
    log("Training text TF-IDF fallback",len(np.unique(Gtr)))
assert len(Gtr)==len(train) and np.bincount(Gtr).max()<=18
if a.check_groups:
    assert len(test)==3 and len(Gte)==3 and len(train)-len(np.unique(Gtr))>=32
    log("MIX6_GROUPS_OK",len(train),len(test))
    sys.exit(0)''')
src[66]='''if FAST_COMMIT:
    from kimi_plan import verify_inputs
    from duel_apply import folders
    assert len(verify_inputs()[0]) == 8
    folders(Path("/kaggle/input"))
    print("MIX6_KIMI_ATLAS_OK",flush=True)
    subprocess.run([sys.executable,"check_prompt_dp.py"],check=True,timeout=180)
    print("MIX6_DP_OK",flush=True)
    subprocess.run([sys.executable,"-u","infer.py","--data",DATA,"--models","[]",
        "--group_embed_base",NATIVE_BASE,"--group_embed_assets",NATIVE,
        "--group_sim","0.70","--adapt_thr","0.15","--mix_from",str(MIX_FROM),"--check_groups"],
        check=True,timeout=2100,env=dict(os.environ,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))
    print("MIX6_PREFLIGHT_OK",flush=True)
''' +src[66]
kept=[]
for i,c in enumerate(nb['cells']):
    if i in (39,43,60,68,69,70) or c['cell_type']=='markdown' and i not in (0,71):continue
    c['source']=src[i].splitlines(True)
    c['metadata']={}
    if c['cell_type']=='code':
        c.update(outputs=[],execution_count=None)
        body=src[i]
        if body.startswith('%%writefile'):
            header,body=body.split('\n',1)
            if header.endswith('.json'):json.loads(body)
            else:ast.parse(body,filename=header)
        else:ast.parse(body)
        assert 'prompt_id' not in body
    kept.append(c)
nb['cells']=kept
(D/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
(D/meta['code_file']).write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
print(meta['id'],len(kept))
