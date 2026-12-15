"""CPU regression tests for the V4 posterior and separate text-only group construction."""
import json, os, sys, subprocess, tempfile
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
cells=[''.join(c['source']) for c in json.loads((D/'mix6.ipynb').read_text())['cells']]
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    for c in cells:
        if c.startswith('%%writefile '):
            head,body=c.split('\n',1)
            (root/head.split()[-1]).write_text(body)
    sys.path.insert(0,td)
    import gauss as ga
    rng=np.random.default_rng(49)
    prm=dict(m=rng.normal(size=(18,6)),lam=np.full(6,.75),T1=3.,Tg=3.)
    for n in (2,5,6,7,9,10,18):
        x=rng.normal(size=(n,6))
        actual=ga.group_logpost(x,prm,cfg={'mix_from':6,'n_exact':5})
        pure=ga.gaussian_log_marginals(x,prm['m'],prm['lam'],3.)
        approx=ga.em_marginals(x,prm['m'],prm['lam'],3.,5,True)
        np.testing.assert_allclose(np.exp(actual),np.exp(pure) if n<6 else .5*(np.exp(pure)+np.exp(approx)),atol=1e-8)
    print('Exact / mixed 2,5,6,7,9,10,18 OK',flush=True)
    subprocess.run([sys.executable,'check_prompt_dp.py'],cwd=td,check=True)
    # Replace just the GPU call with deterministic vectors, preserve grouping and CSV paths.
    (root/'qwen_groups.py').write_text("""import numpy as np,sys,pandas as pd
p=lambda k:sys.argv[sys.argv.index(k)+1]
df=pd.read_csv(p('--query'),dtype={'id':str})
assert list(df.columns)==['text'] and len(df)==2702
rng=np.random.default_rng(42)
z=np.repeat(rng.normal(size=(451,64)),6,axis=0)[:len(df)]
np.save(p('--out'),z/np.linalg.norm(z,axis=1,keepdims=True))
""")
    cmd=[sys.executable,"infer.py","--data",str(D.parents[1]/"artifacts/qlora_data"),"--models","[]",
         "--group_embed_base","standin","--group_embed_assets","standin","--group_work",td,"--group_sim",".70","--mix_from","6","--check_groups"]
    result=subprocess.check_output(cmd,cwd=td,text=True)
    print(result[-380:])
    assert 'MIX6_GROUPS_OK 2699 3' in result
