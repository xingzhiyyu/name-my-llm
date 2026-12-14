"""Paired evaluation of the exact A/B switch, holding the PB115 proxy fixed."""
import ast, inspect, io, json, base64, subprocess, textwrap
from pathlib import Path
import numpy as np
from artifacts.modernbert_large import eval_pb115_6mod as ev
from deberta_marked.compare_modern import remote,root
import sys

# Keep component extraction, PB115 split and preprocessing identical to the deployed evaluation.
s=inspect.getsource(ev.main)
s=s[s.index('    train ='):s.index('    # Evaluate all systems')]
s+='''    return dict(y=y,ids=np.array(ids.tolist()),classes=classes,evidence=evidence,W=W.toarray(),
                 alpha=alpha,w_sum=w_sum,n_eff=n_eff,old=z_deb, M1=z_mb_s1,M2=z_mb_e6,
                 fixed=.75*(W5[0]*zl+W5[2]*zq_r+W5[3]*zm+W5[4]*zg)+.25*zmb_e6)
'''
ns=vars(ev).copy()
exec('def get_inputs():\n'+s,ns)
buf=io.BytesIO()
np.savez_compressed(buf,**ns['get_inputs']())
nb=json.loads(next((root/'kaggle_submission/six_model_debmark_plus2_ab_kernel').glob('*.ipynb')).read_text())
pb=''.join(nb['cells'][3]['source']).split('\n',1)[1]
fns='\n'.join(ast.unparse(f) for f in ast.parse(pb).body if isinstance(f,ast.FunctionDef) and f.name in ('blend_pb115','marginal_logodds'))
prog='import numpy as np\nfrom scipy.special import softmax,log_softmax\nSINKHORN_ITERS=30\n'+fns+'\n'+inspect.getsource(ev.apply_pb115)+inspect.getsource(ev.center_self_included)+inspect.getsource(ev.sinkhorn)
prog+=remote[:remote.index('    corr=')]+'''
    out=[]
    for key in ('old','new'):
        z=center_self_included(arrays[key]/1.062,ref['W'],ref['alpha'],ref['w_sum'],ref['n_eff'])
        base=sinkhorn(softmax(1.362*(ref['fixed']+0.75*0.1615*z),axis=1))
        final=apply_pb115(base,ref['evidence'],ref['classes'].tolist(),blend_pb115,marginal_logodds)
        print(key,'base',int((base.argmax(1)==y).sum()),'PB115',int((final.argmax(1)==y).sum()))
        out.append(final.argmax(1))
    a,b=out
    assert (a==y).sum()==410
    print('changed',int((a!=b).sum()),'won',int(((b==y)&(a!=y)).sum()),'lost',int(((a==y)&(b!=y)).sum()))
try:run()
except Exception as e:print(type(e).__name__);raise SystemExit(1)
'''
if '--fp16' in sys.argv:
    from deberta_marked.test_ab import src as inference,val
    prog=prog[:prog.index("    repo=")]+"""    ref=np.load(io.BytesIO(base64.b64decode(data)))
    y=ref["y"]
    i=[row_ids.index(x) for x in ref["ids"]]
    j=[classes.index(x) for x in ref["classes"]]
    arrays={"new":fp_z[np.ix_(i,j)].astype(float),"old":ref["old"]}
"""+prog[prog.index("    out=[]"):]
    src=inference+'\nimport io\nfp_z=z\nrow_ids='+repr(val.id.tolist())+'\ndata='+repr(base64.b64encode(buf.getvalue()))+'\n'+prog
    token='__NO_TOKEN__'
else:
    token=next(x.split('=',1)[1].strip().strip('"\'') for x in (root/'.env').read_text().splitlines() if x.startswith('MODELSCOPE_API_TOKEN='))
    src='token='+repr(token)+'\ndata='+repr(base64.b64encode(buf.getvalue()))+'\n'+prog
p=subprocess.run(['ssh','-F',str(Path.home()/'.ssh/cindy.conf'),'-o','BatchMode=yes','win-gpu-5-2',r'D:\dl-env\Scripts\python.exe -X utf8 -'],input=src,text=True,capture_output=True,timeout=300,errors="replace")
print(p.stdout.replace(token,'***')[:350])
if p.returncode: print('failure',p.stderr.splitlines()[-1][:90].replace(token,'***') if p.stderr else '')
