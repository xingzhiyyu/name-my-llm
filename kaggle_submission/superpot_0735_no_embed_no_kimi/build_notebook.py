"""Rebuild the joint ablation from the original 59812995 notebook without touching it."""
import ast
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "super_pot_0737_plus_ours3_kernel"
meta = json.loads((SRC / 'kernel-metadata.json').read_text())
nb = json.loads((SRC / meta['code_file']).read_text())
assert meta['id'].endswith('/name-that-llm-0737-atlas-glm05-ours3')
meta.update(id='xingzhiyu111/name-that-llm-0735-no-embed-no-kimi',
            title='Name That LLM 0735 No Embed No Kimi', code_file='no_embed_no_kimi.ipynb')
old = meta['model_sources']
meta['model_sources'] = [m for m in old if '/kimi-k3-int3-t4/' not in m and '/qwen-3-embedding/' not in m]
assert len(old) - len(meta['model_sources']) == 9
for key in ('kaggle','ntl_reference'):
    nb['metadata'].pop(key,None)
cells = nb['cells']
s = [''.join(c['source']) for c in cells]
def cut(i, start, end):
    a = s[i].index(start)
    b = s[i].index(end, a)
    s[i] = s[i][:a] + s[i][b:]

s[0] = """# Name That LLM | SuperPot 0.735 without Qwen3-Embedding or Kimi inference

Joint ablation from submission 59812995. Native Q8 and Qwen embedding clustering are removed.
Text grouping uses the existing TF-IDF path. The separate Kimi reader and its shared GLM
queue are disabled. Kimi remains a valid output class. All other model weights are unchanged.
The original authors and source links are credited below.
"""
s[3] = s[3].replace('USE_KIMI = True','USE_KIMI = False')
s[14] = ''.join(l for l in s[14].splitlines(True) if 'qwen-3-embedding/' not in l).replace(
    '17 shared inputs found', 'Shared inputs checked')
cut(16, '    NATIVE = os.path.dirname(', '    LB_ROOT =')
s[16] = ''.join(l for l in s[16].splitlines(True) if 'NATIVE' not in l)
cut(33, 'if a.group_embed_base:', 'LP = {}')
s[33] = s[33].split('def native_stage(P):')[0].rstrip()+'\n'
s[33] = ''.join(l for l in s[33].splitlines(True) if not l.startswith(('p.add_argument("--native_', 'p.add_argument("--group_')))
cut(36, '        "--native_dir",', '        "--optional_deadline",')
cut(36, '        "--group_embed_base",', '        "--gsq_dir",')
s[62] = s[62].replace('NTL_KIMI="1" if USE_KIMI else "0"', 'NTL_KIMI="0"')
s[74] = 'if not FAST_COMMIT:\n    kimi_report = {"status": "disabled"}\n'
# Keep kimi_plan.py for the two CPU-only helpers imported by ATLAS.
s[92] = s[92][:s[92].index('    _prev_texts =')].replace('all 39 mounts + live GPU inference for all 3 custom models','shared inputs + live ModernBERT inference').replace('checking all 39 inputs + 3 custom models','checking inputs and the modified inference path')
s[92] += '''    assert not USE_KIMI and "kimi-k3" in VALID_LABELS and len(VALID_LABELS) == 18
    assert not any(Path(x).exists() for x in ("native_q8.py", "qwen_groups.py", "kimi_apply.py", "kimi_reader.py", "kimi_worker.py"))
    from duel_apply import folders
    folders(Path("/kaggle/input"))
    _spec = dict(name="ours_mbert", type="ours_mbert", ckpt=_mbert, bs=16, max_len=512, temp=3.67, w=1.5)
    _saved = "/kaggle/temp/ablation_check.npz"
    Path(_saved).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "infer.py", "--models", json.dumps([_spec]), "--data", DATA,
                    "--adapt_thr", "0.15", "--sinkhorn", "0.30", "--sinkhorn_target_mix", "0.35",
                    "--out", OUT, "--save_final_logits", _saved], check=True)
    with np.load(_saved, allow_pickle=False) as _f:
        assert _f["logits"].shape == (3, 18) and np.isfinite(_f["logits"]).all()
        assert _f["ids"].tolist() == EXPECTED_IDS
        assert _f["labels"][_f["logits"].argmax(1)].tolist() == validate_submission(OUT).model.tolist()
    print("NO_EMBED_NO_KIMI_OK", flush=True)
    _chk = subprocess.run([sys.executable, "v1_stage.py", "--help"], capture_output=True, text=True, check=True)
    assert "--glm-offset" in _chk.stdout
    print("FAST_COMMIT SMOKE TEST PASSED", flush=True)
'''
s[93]=s[93].replace('Three placeholders check the file format.', 'Three ModernBERT predictions checked.')
omit = {12,22,53,69,71,73,95}
nb['cells'] = []
for i,c in enumerate(cells):
    if i in omit or (c['cell_type']=='markdown' and i not in (0,96)):
        continue
    if c['cell_type']=='code':
        c.update(outputs=[],execution_count=None)
        src = s[i]
        if src.startswith('%%writefile '):
            fname, src = src.split('\n',1)
            if fname.endswith('.json'):
                json.loads(src)
                src = ''
        ast.parse(src)
    c['source'] = s[i].splitlines(True)
    nb['cells'].append(c)
code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
for needle in ['qwen-3-embedding/', 'native_q8.py','qwen_groups.py','kimi_apply.py','kimi_reader.py','kimi_worker.py','--native_', '--group_embed', 'NATIVE_BASE']:
    assert needle not in code.replace(s[92],''),needle
assert 'USE_KIMI = False' in code and 'NTL_KIMI="0"' in code
assert all(x in s[36] for x in ['ours_mbert','ours_qdepth','ours_llama_mean','q8v5','--gsq_share'])
assert 'GLM_OFFSET = 0.50' in s[3] and 'USE_ATLAS = True' in s[3]
(OUT/meta['code_file']).write_text(json.dumps(nb,ensure_ascii=False,indent=1))
(OUT/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print(meta['id'],len(nb['cells']),len(meta['model_sources']))
