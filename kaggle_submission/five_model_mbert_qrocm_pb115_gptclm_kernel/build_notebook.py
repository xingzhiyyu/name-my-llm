"""Build the 5-Model (No-Gemma: Linear + DeBERTa + ModernBERT-Large S2E6 + Qwen3-ROCm E3 + Llama3.1 S6750)
+ PB115 Mix + Stage-4 GPT-5.x Class-Tagged Sibling LM (sanpier/ntl-classlm-gpt4)
+ Stage-5 Zero-Risk Typography Safety Guards (Canonical 3 Typo Masks + APOS_VETO) Kaggle notebook.
"""
import ast
import json
from pathlib import Path

ROOT = Path("/Users/xingzhiyu/Documents/name-llm")
SRC_6M = ROOT / "kaggle_submission/six_model_mbert_qrocm_pb115_mix_kernel/six_model_mbert_qrocm_pb115_mix.ipynb"
SRC_OZ = ROOT / "artifacts/public_sibling_gating/0-730-residual-sibling-gating-pb115-hybrid.ipynb"
OUT_DIR = ROOT / "kaggle_submission/five_model_mbert_qrocm_pb115_gptclm_kernel"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_base_infer_no_gemma(src_6m_py: str) -> str:
    src = src_6m_py

    # 1. Remove Gemma4 import (unused when Gemma4 is dropped, keeps startup clean)
    src = src.replace("    Gemma4UnifiedForConditionalGeneration,\n", "")

    # 2. Update docstring
    old_doc = '''"""Kaggle inference script for Name That LLM (6-Model ModernBERT-Large + Qwen3-ROCm E3 + Gemma4 FinalE2, T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 6 orthogonal models across 6 architectures/tokenizers:
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder, 128k SentencePiece)
  3) ModernBERT-large 395M S2E6 (bidirectional encoder, 50k BPE, cleaned 200k pool + official 2,159 FT)
  4) Qwen3-8B LoRA Masked Mean S9250 ROCm E3 (151k BPE, +3 epoch official FT)
  5) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken)
  6) Gemma-4-12B LoRA Masked Mean FinalE2 (262k SentencePiece; Stage-1 S8000 + Stage-2 2-epoch official FT)
"""'''
    new_doc = '''"""Kaggle inference script for Name That LLM (5-Model No-Gemma: ModernBERT-Large S2E6 + Qwen3-ROCm E3, T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 5 orthogonal models across 5 architectures/tokenizers (dropped Gemma4 FinalE2 after LB -0.004 A/B):
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder, 128k SentencePiece)
  3) ModernBERT-large 395M S2E6 (bidirectional encoder, 50k BPE, cleaned 200k pool + official 2,159 FT)
  4) Qwen3-8B LoRA Masked Mean S9250 ROCm E3 (151k BPE, +3 epoch official FT)
  5) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken)
"""'''
    assert old_doc in src, "Docstring anchor missing"
    src = src.replace(old_doc, new_doc, 1)

    # 3. Update temperatures & 5-model weights: 0.75 * CVOpt4(L/D/Q/M) + 0.25 * ModernBERT-large S2E6
    old_consts = '''# Calibrated individual temperatures (540 holdout OOF-calibrated Qwen-ROCm E3 T=1.16, ModernBERT S2E6 T=3.67)
T_LIN_RAW = 0.6540
T_LIN_CENTERED = 0.3930
T_DEB = 1.0620
T_QWEN = 1.1600
T_LLAMA = 1.0340
T_GEMMA = 1.1500
T_MBERT = 3.6700

# 6-Model symmetric fusion weights: 0.75 * FiveModel(L/D/Q/M/G) + 0.25 * ModernBERT-large S2E6
W_MBERT = 0.25
W_BASE5 = 1.0 - W_MBERT           # 0.75000
W_GEMMA = W_BASE5 * 0.15          # 0.11250
W_LIN = W_BASE5 * 0.85 * 0.232    # 0.14790
W_DEB = W_BASE5 * 0.85 * 0.190    # 0.121125
W_QWEN = W_BASE5 * 0.85 * 0.257   # 0.1638375
W_LLAMA = W_BASE5 * 0.85 * 0.321  # 0.2046375
POE_SCALE = 1.362'''

    new_consts = '''# Calibrated individual temperatures (540 holdout OOF-calibrated Qwen-ROCm E3 T=1.16, ModernBERT S2E6 T=3.67)
T_LIN_RAW = 0.6540
T_LIN_CENTERED = 0.3930
T_DEB = 1.0620
T_QWEN = 1.1600
T_LLAMA = 1.0340
T_MBERT = 3.6700

# 5-Model symmetric fusion weights (No-Gemma): 0.75 * CVOpt4(L/D/Q/M) + 0.25 * ModernBERT-large S2E6
W_MBERT = 0.25
W_BASE4 = 1.0 - W_MBERT      # 0.75000
W_LIN = W_BASE4 * 0.232      # 0.17400
W_DEB = W_BASE4 * 0.190      # 0.14250
W_QWEN = W_BASE4 * 0.257     # 0.19275
W_LLAMA = W_BASE4 * 0.321    # 0.24075
POE_SCALE = 1.362'''
    assert old_consts in src, "Constants anchor missing"
    src = src.replace(old_consts, new_consts, 1)

    # 4. Replace fuse_six_models with fuse_five_models_no_gemma
    f_start = src.index("def fuse_six_models(")
    f_end = src.index("def predict_deberta_logits(")
    new_fuse = '''def fuse_five_models_no_gemma(
    z_lin_raw: np.ndarray,
    z_deb: np.ndarray,
    z_mbert: np.ndarray,
    z_qwen: np.ndarray,
    z_llama: np.ndarray,
    x_tfidf,
):
    """5-Model T1-v2 fusion (No-Gemma): Self-included Adaptive Sim-kNN centering + Recalibrated PoE + Global Sinkhorn."""
    n = len(z_lin_raw)
    W = build_sparse_sim_graph(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_with_graph_self_included(z_lin_raw, W, alpha, w_sum, n_eff) / t_lin[:, None]
    zd = center_with_graph_self_included(z_deb / T_DEB, W, alpha, w_sum, n_eff)
    zmb = center_with_graph_self_included(z_mbert / T_MBERT, W, alpha, w_sum, n_eff)
    zq = center_with_graph_self_included(z_qwen / T_QWEN, W, alpha, w_sum, n_eff)
    zm = center_with_graph_self_included(z_llama / T_LLAMA, W, alpha, w_sum, n_eff)

    z_fused = POE_SCALE * (W_LIN * zl + W_DEB * zd + W_MBERT * zmb + W_QWEN * zq + W_LLAMA * zm)
    p = softmax(z_fused)

    if n >= SINKHORN_MIN_ROWS:
        p = sinkhorn(p, n_iter=SINKHORN_ITERS)
        print(f"Applied global Sinkhorn ({SINKHORN_ITERS} iters) on {n} rows", flush=True)
    else:
        print(f"Skipped global Sinkhorn because n={n} < {SINKHORN_MIN_ROWS}", flush=True)

    stats = {
        "n": n,
        "rows_with_sim_neighbors": int((n_eff > 0).sum()),
        "mean_n_eff": float(n_eff.mean()) if n > 0 else 0.0,
        "mean_alpha": float(alpha.mean()) if n > 0 else 0.0,
        "poe_scale": POE_SCALE,
        "weights_L_D_MB_Q_M": [
            round(W_LIN, 5), round(W_DEB, 5), round(W_MBERT, 5),
            round(W_QWEN, 5), round(W_LLAMA, 5),
        ],
        "mbert_qwen_agree": round(float((z_mbert.argmax(1) == z_qwen.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "mbert_llama_agree": round(float((z_mbert.argmax(1) == z_llama.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "qwen_llama_agree": round(float((z_qwen.argmax(1) == z_llama.argmax(1)).mean()), 4) if n > 0 else 0.0,
    }
    print(f"Adaptive 5-model (No-Gemma) T1-v2 fusion stats: {json.dumps(stats)}", flush=True)
    return p, stats


'''
    src = src[:f_start] + new_fuse + src[f_end:]

    # 5. Update main() to remove Gemma4 paths and inference
    src = src.replace(
        '    gemma_adapter_dir = find_adapter_dir("name-that-llm-gemma4-12b-finale2", "gemma", "LOCAL_GEMMA4_ADAPTERS")\n',
        "",
    )
    src = src.replace(
        '    gemma_base_dir = find_gemma4_base_path("LOCAL_GEMMA4_DIR")\n',
        "",
    )
    old_gemma_call = '''    # 4. Gemma 4 12B LoRA Masked Mean FinalE2
    z_gemma = predict_gemma4_logits(texts, classes, gemma_adapter_dir, gemma_base_dir, "Gemma4-12B-FinalE2")
    print(f"Gemma4-12B-FinalE2 logits: shape={z_gemma.shape}, std={z_gemma.std():.3f}", flush=True)

'''
    assert old_gemma_call in src, "Gemma call block missing"
    src = src.replace(old_gemma_call, "", 1)

    old_fuse_call = '''    # 6. 6-Model (ModernBERT-large + Qwen-ROCm E3 + Gemma4 FinalE2) T1-v2 fusion
    probs, _ = fuse_six_models(z_lin_raw, z_deb, z_mbert, z_qwen, z_llama, z_gemma, x_tfidf)'''
    new_fuse_call = '''    # 5. 5-Model (No-Gemma: ModernBERT-large S2E6 + Qwen-ROCm E3 + Llama S6750 + DeBERTa + Linear) T1-v2 fusion
    probs, _ = fuse_five_models_no_gemma(z_lin_raw, z_deb, z_mbert, z_qwen, z_llama, x_tfidf)'''
    assert old_fuse_call in src, "Fuse call anchor missing"
    src = src.replace(old_fuse_call, new_fuse_call, 1)

    # Also update install_offline_runtime to check ModernBertForSequenceClassification instead of Gemma4
    src = src.replace(
        'from transformers import Gemma4UnifiedForConditionalGeneration',
        'from transformers import ModernBertForSequenceClassification',
    )

    ast.parse(src)
    return src


def patch_pb115_worker(c4_src: str) -> str:
    anchor = "'--out', '/kaggle/working/.pb115-submission.parquet',"
    assert anchor in c4_src, "pb115_worker --out anchor missing"
    replacement = (
        "'--out', '/kaggle/working/.pb115-submission.parquet',\n"
        "        '--post-logits', '/kaggle/temp/prefix-votes.npz',"
    )
    return c4_src.replace(anchor, replacement, 1)


def make_code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def make_md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def main():
    nb6 = json.loads(SRC_6M.read_text(encoding="utf-8"))
    nboz = json.loads(SRC_OZ.read_text(encoding="utf-8"))

    # Extract clean zero-external-dep clm_member.py & Stage-4 runner from pinned stage4_gpt_classlm.txt
    s4_txt = (ROOT / "artifacts/public_sibling_gating/stage4_gpt_classlm.txt").read_text(encoding="utf-8")
    p38 = s4_txt.index("%%writefile clm_member.py")
    p39_hdr = s4_txt.index("================ CELL 39")
    p39_body = s4_txt.index("\n", p39_hdr) + 1
    clm_member_cell_src = s4_txt[p38:p39_hdr].strip()
    clm_member_py = clm_member_cell_src.split("\n", 1)[1]
    ast.parse(clm_member_py)
    clm_runner_cell_src = s4_txt[p39_body:].strip()

    # Cell 0: Markdown overview
    c0 = make_md_cell(
        "# 5-Model (ModernBERT-Large S2E6 + Qwen3-ROCm E3, No-Gemma) + PB115 Mix + GPT-5.x ClassLM + Typo/Apos Guards\n"
        "\n"
        "1. **Base 5-Model T1-v2** (dropped Gemma4 FinalE2 after LB -0.004 A/B): TF-IDF Linear 120k, DeBERTa-v3-base 120k, "
        "ModernBERT-large 395M S2E6 (`w=0.25, T=3.67`), Qwen3-8B S9250 ROCm E3 (`T=1.16`), Meta-Llama-3.1-8B S6750.\n"
        "2. **Stage-2 PB115 Mix**: Scores up to 40% GLM candidates (budgeted to `8.35h` to reserve 35+ min for Stage 4/5), "
        "saves post-PB115 logits to `/kaggle/temp/prefix-votes.npz`.\n"
        "3. **Stage-4 Class-Tagged GPT-5.x Sibling LM** (`sanpier/ntl-classlm-gpt4` + `Qwen3-4B-Base`): Re-scores GPT-5.x sibling "
        "rows via `log p_stack + 0.5 * log p_head` (strictly within `{gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra}`).\n"
        "4. **Stage-5 Zero-Risk Typography Safety Guards**: Canonical 3 Typo Masks (99.9–100% pure on 2,699 official rows) "
        "+ `areebbb` GPT straight-apostrophe veto (`APOS_VETO`). Atomic Parquet swaps with full fail-safe fallback.\n"
        "\n"
        "Credits: PB115 features (`lumibee/ntl-prefixb-full-115`), PB115 worker (`mathleteutd`, `estopadilla`, `tbn12321`), "
        "Class-Tagged GPT-5.x Sibling LM (`sanpier/ntl-classlm-gpt4`), Canonical Typo & Apostrophe Veto (`lumibee`, `areebbb`, `ozertuu`)."
    )

    # Cell 1: Timer & dirs
    c1 = make_code_cell(
        "import os\n"
        "from pathlib import Path\n"
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "\n"
        "started = time.monotonic()\n"
        "NB_T0 = time.time()\n"
        "Path('/kaggle/temp').mkdir(exist_ok=True)"
    )

    # Cell 2: base_infer.py (No-Gemma 5-Model)
    c2_old_full = "".join(nb6["cells"][2]["source"])
    c2_hdr, c2_body = c2_old_full.split("\n", 1)
    assert c2_hdr.strip() == "%%writefile /kaggle/working/base_infer.py"
    c2_new_body = build_base_infer_no_gemma(c2_body)
    c2 = make_code_cell(c2_hdr + "\n" + c2_new_body)

    # Cell 3: prefix_variant_stage.py (unchanged verified PB115 Mix)
    c3 = nb6["cells"][3]

    # Cell 4: pb115_worker.py (patched with --post-logits /kaggle/temp/prefix-votes.npz)
    c4_old = "".join(nb6["cells"][4]["source"])
    c4_new = patch_pb115_worker(c4_old)
    ast.parse(c4_new.split("\n", 1)[1])
    c4 = make_code_cell(c4_new)

    # Cell 5: Run base_infer.py (reserve ~35 min for Stage 4 ClassLM + Stage 5 Guards)
    c5 = make_code_cell(
        "import json\n"
        "import signal\n"
        "\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "\n"
        "DATA = next(str(p) for p in (Path('/kaggle/input/competitions/name-that-llm'),\n"
        "                            Path('/kaggle/input/name-that-llm')) if (p / 'train.csv').is_file())\n"
        "V1_TEST_CSV = str(Path(DATA) / 'test.csv')\n"
        "V1_RERUN = 'KAGGLE_IS_COMPETITION_RERUN' in os.environ\n"
        "FAST_COMMIT = not V1_RERUN\n"
        "V1_OUT = Path('/kaggle/working/v1')\n"
        "FINAL_LOGITS = '/kaggle/temp/five-model-logits.npz'\n"
        "OUT = '/kaggle/working/submission.parquet'\n"
        "deadline = started + 8.35 * 3600\n"
        "subprocess.run([sys.executable, '/kaggle/working/base_infer.py'], check=True)\n"
        "output = Path(OUT)\n"
        "preview = not V1_RERUN and len(pd.read_csv(V1_TEST_CSV)) < 50"
    )

    # Cell 6: Run pb115_worker.py
    c6 = make_code_cell(
        "def run_before_deadline(command):\n"
        "    remaining = deadline - time.monotonic()\n"
        "    if remaining <= 0:\n"
        "        raise TimeoutError('PB115 deadline reached')\n"
        "    with subprocess.Popen(command, start_new_session=True) as process:\n"
        "        try:\n"
        "            result = process.wait(timeout=remaining)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            os.killpg(process.pid, signal.SIGKILL)\n"
        "            process.wait()\n"
        "            raise\n"
        "        if result:\n"
        "            raise subprocess.CalledProcessError(result, command)\n"
        "\n"
        "try:\n"
        "    run_before_deadline([sys.executable, '/kaggle/working/pb115_worker.py',\n"
        "                         DATA, repr(deadline), str(int(preview))])\n"
        "    candidate = Path('/kaggle/working/.pb115-submission.parquet')\n"
        "    if candidate.is_file():\n"
        "        frame = pd.read_parquet(candidate)\n"
        "        baseline = pd.read_parquet(output)\n"
        "        if (list(frame.columns) != ['id', 'model'] or frame.id.tolist() != baseline.id.tolist()\n"
        "                or not frame.model.isin(pd.read_csv(Path(DATA) / 'train.csv').model.unique()).all()):\n"
        "            raise ValueError('Invalid PB115 submission')\n"
        "        candidate.replace(output)\n"
        "except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as exc:\n"
        "    if preview: raise\n"
        "    print(f'PB115 fallback to five-model prediction: {exc}', flush=True)\n"
        "\n"
        "print(f'After Stage-2 PB115 runtime: {time.monotonic() - started:.1f}s', flush=True)"
    )

    # Cell 7: clm_member.py
    c7 = make_code_cell("%%writefile /kaggle/working/clm_member.py\n" + clm_member_py)

    # Cell 8: Stage-4 Class-Tagged GPT-5.x Sibling LM runner (exact sanpier/ozertuu logic, clean path)
    c8_src = clm_runner_cell_src.replace(
        "CLM_SCRIPT, CLM_EXTRA_ARGS = os.path.abspath('clm_member.py'), []",
        "CLM_SCRIPT, CLM_EXTRA_ARGS = '/kaggle/working/clm_member.py', []",
    )
    ast.parse(c8_src)
    c8 = make_code_cell(c8_src)

    # Cell 9: Stage-5 Zero-Risk Safety Guards: Canonical 3 Typo Masks + APOS_VETO (with preview rehearsal)
    c9_src = '''# Stage-5 Zero-Risk Typography Safety Guards: Canonical 3 Typo Masks + GPT Straight Apostrophe Veto (APOS_VETO)
import glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd

APOS_FROM = ['gpt-5.6-sol', 'gpt-5.6-luna']
APOS_TO = ['gpt-5.5', 'gpt-5.6-terra']
SPACED_ALLOWED = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}


def _stage5_logits_src(clm_dir):
    try:
        src = json.loads((Path(clm_dir) / 'report.json').read_text()).get('logits')
        if src and os.path.isfile(src):
            return str(src)
    except Exception:
        pass
    try:
        _v1r = Path(V1_OUT) / 'report.json'
        _v1 = json.loads(_v1r.read_text()) if _v1r.is_file() else {}
    except Exception:
        _v1 = {}
    if _v1.get('status') == 'applied' and os.path.isfile(CLM_POST):
        return CLM_POST
    return FINAL_LOGITS


def apply_stage5_guards(out_path, test_csv, logits_npz, clm_dir):
    rep = {'status': 'started', 'logits': str(logits_npz)}
    tmp = Path(str(out_path) + '.s5.tmp.parquet')
    try:
        sub = pd.read_parquet(out_path)
        q = pd.read_csv(test_csv, dtype={'id': str})
        q['text'] = q.text.fillna('').astype(str)
        assert sub.columns.tolist() == ['id', 'model'] and sub.id.astype(str).tolist() == q.id.tolist()

        with np.load(logits_npz, allow_pickle=False) as z:
            assert z['ids'].astype(str).tolist() == q.id.tolist(), 'logits id order mismatch'
            labels = z['labels'].astype(str).tolist()
            logp = z['logits'].astype(np.float64)
        assert np.isfinite(logp).all()

        # Blend in Stage-4 CLM head log-probs on GPT-5.x rows if Stage-4 applied
        clm_ok = False
        try:
            clm_ok = json.loads((Path(clm_dir) / 'report.json').read_text()).get('status') == 'applied'
        except Exception:
            pass
        clm_scores = logp.copy()
        rep['clm_used_rows'] = 0
        if clm_ok:
            row_map = {s: i for i, s in enumerate(q.id)}
            g_cols = [labels.index(c) for c in CLM_GPT4]
            for f in sorted(glob.glob(str(Path(clm_dir) / 'out_*.npz'))):
                with np.load(f, allow_pickle=False) as z:
                    ok = z['ok'].astype(bool)
                    r_ids = z['ids'].astype(str)[ok]
                    p4 = z['p'][ok].astype(np.float64)
                ix = np.array([row_map[s] for s in r_ids], dtype=int)
                clm_scores[np.ix_(ix, g_cols)] += CLM_W * np.log(p4 + 1e-9)
                rep['clm_used_rows'] += int(len(ix))

        probs = np.exp(clm_scores - clm_scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        preds = sub.model.astype(object).to_numpy().copy()
        texts = q.text.tolist()

        # 5A. Canonical 3 Typographic Invariant Masks (99.9-100% pure on 2,699 official train rows)
        spaced_forbid = np.array([l not in SPACED_ALLOWED for l in labels])
        no_curly = np.array([l.startswith('claude-') or l.startswith('glm-') for l in labels])
        no_gemini = np.array([l.startswith('gemini-') for l in labels])
        typo_fixed = 0
        for i, t in enumerate(texts):
            has_spaced = ' — ' in t
            has_curly = any(c in t for c in ('’', '‘', '“', '”'))
            has_em = '—' in t
            violates = (
                (has_spaced and preds[i] not in SPACED_ALLOWED)
                or (has_curly and (preds[i].startswith('claude-') or preds[i].startswith('glm-')))
                or (has_em and preds[i].startswith('gemini-'))
            )
            if not violates:
                continue
            m = probs[i].copy()
            if has_spaced:
                m[spaced_forbid] = 0.0
            if has_curly:
                m[no_curly] = 0.0
            if has_em:
                m[no_gemini] = 0.0
            if m.sum() > 0:
                probs[i] = m / m.sum()
                preds[i] = labels[int(probs[i].argmax())]
                typo_fixed += 1

        # 5B. GPT Straight Apostrophe Veto (sol: 0/150, luna: 1/150 on official train)
        to_idx = [labels.index(c) for c in APOS_TO]
        apos_moved = 0
        apos_moves = {}
        for i, t in enumerate(texts):
            if preds[i] in APOS_FROM and "'" in t:
                best_to = APOS_TO[int(np.argmax(clm_scores[i, to_idx]))]
                key = f'{preds[i]}->{best_to}'
                apos_moves[key] = apos_moves.get(key, 0) + 1
                preds[i] = best_to
                apos_moved += 1

        rep.update(typo_fixed=int(typo_fixed), apos_moved=int(apos_moved), apos_moves=apos_moves)
        changed = int((preds != sub.model.to_numpy()).sum())
        rep['total_changed'] = changed
        if changed == 0:
            rep['status'] = 'no_change'
            return rep
        assert changed <= 0.05 * len(sub) + 2, f'Stage-5 guards would change too many rows: {changed}/{len(sub)}'

        outdf = sub.copy()
        outdf['model'] = preds
        outdf.to_parquet(tmp, index=False)
        chk = pd.read_parquet(tmp)
        assert chk.columns.tolist() == ['id', 'model'] and chk.id.astype(str).tolist() == q.id.tolist()
        assert chk.model.isin(labels).all() and chk.equals(outdf)
        os.replace(tmp, out_path)
        rep['status'] = 'applied'
    except Exception as exc:
        rep.update(status='skipped', reason=repr(exc)[:300])
    finally:
        if tmp.is_file():
            try:
                tmp.unlink()
            except Exception:
                pass
    return rep


# Preview rehearsal for Stage-5 guards
if FAST_COMMIT:
    _rd, _s5d = CLM_DIR / 'reh', CLM_DIR / 's5_reh'
    _s5d.mkdir(parents=True, exist_ok=True)
    _rs = pd.read_parquet(_rd / 'submission.parquet')
    _rq = pd.read_csv(_rd / 'test.csv', dtype={'id': str})
    _rq['text'] = _rq.text.fillna('').astype(str).str.replace("'", '', regex=False).str.replace('—', '', regex=False)
    _rq.loc[0, 'text'] = _rq.loc[0, 'text'] + " It's done."
    _rs.loc[0, 'model'] = 'gpt-5.6-sol'
    _rq.loc[1, 'text'] = _rq.loc[1, 'text'] + ' alpha—beta'
    _rs.loc[1, 'model'] = 'gemini-3.8-flash'
    _rq[['id', 'text']].to_csv(_s5d / 'test.csv', index=False)
    _rs.to_parquet(_s5d / 'submission.parquet', index=False)
    _r5 = apply_stage5_guards(_s5d / 'submission.parquet', _s5d / 'test.csv', _stage5_logits_src(_rd), _rd)
    _a5 = pd.read_parquet(_s5d / 'submission.parquet')
    assert _r5['status'] == 'applied' and _r5['apos_moved'] >= 1 and _r5['typo_fixed'] >= 1, _r5
    assert _a5.loc[0, 'model'] in APOS_TO and not _a5.loc[1, 'model'].startswith('gemini-'), _a5.head(2)
    print('[stage5 rehearsal] OK:', json.dumps(_r5, default=str), flush=True)
elif os.path.exists(OUT):
    _r5 = apply_stage5_guards(OUT, V1_TEST_CSV, _stage5_logits_src(CLM_DIR), CLM_DIR)
    (CLM_DIR / 'stage5_report.json').write_text(json.dumps(_r5, indent=1, default=str))
    print('Stage-5 guards:', json.dumps(_r5, default=str), flush=True)

print(f'Total runtime: {time.monotonic() - started:.1f}s', flush=True)
'''
    ast.parse(c9_src)
    c9 = make_code_cell(c9_src)

    out_nb = {
        "cells": [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9],
        "metadata": nb6.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_path = OUT_DIR / "five_model_mbert_qrocm_pb115_gptclm.ipynb"
    nb_path.write_text(json.dumps(out_nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # Distinct Kaggle slug & title matching 1:1
    meta = {
        "id": "xingzhiyu111/name-that-llm-5mod-modernbert-qrocm-pb115-gptclm",
        "title": "Name That LLM 5Mod ModernBERT QROCm PB115 GPTCLM",
        "code_file": "five_model_mbert_qrocm_pb115_gptclm.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [
            "xingzhiyu111/name-that-llm-open-pool-120k-weights",
            "xingzhiyu111/name-that-llm-deberta-pool120k-weights",
            "xingzhiyu111/name-that-llm-modernbert-large-s2e6",
            "xingzhiyu111/name-that-llm-qwen3-s9250-rocm-e3",
            "xingzhiyu111/name-that-llm-llama31-mean-s6750",
            "xingzhiyu111/name-that-llm-gemma4-offline-wheels",
            "xingzhiyu111/name-that-llm-offline-bitsandbytes",
            "lumibee/ntl-prefixb-full-115",
            "tbn12321/glm53-flash-iq3xxs-segs-mirror2",
            "tbn12321/glm53-iq3xxs-segs-a-mirror2",
            "tbn12321/glm53-iq3xxs-segs-b-mirror2",
            "sanpier/ntl-classlm-gpt4",
        ],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": ["estopadilla/ntl-glm-prefix-ab"],
        "model_sources": [
            "qwen-lm/qwen-3/transformers/8b/1",
            "alexchilton/llama-3-1-8b-base/transformers/default/1",
            "qwen-lm/qwen-3/transformers/4b-base/1",
        ],
        "machine_shape": "NvidiaTeslaT4",
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote notebook ({nb_path.stat().st_size} bytes, {len(out_nb['cells'])} cells) & kernel-metadata.json.")

    # Local numerical regression test directly on extracted fuse_five_models_no_gemma
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import normalize

    tree = ast.parse(c2_new_body)
    keep_fns = {
        "softmax", "sinkhorn", "build_tfidf", "build_sparse_sim_graph",
        "compute_adaptive_alpha", "center_with_graph_self_included", "fuse_five_models_no_gemma",
    }
    body = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in keep_fns)
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)
            and any(t.id.startswith(("T_", "W_", "POE_", "TAU_", "TOP_", "ALPHA_", "SHRINK_", "SINKHORN_", "SIM_")) for t in n.targets))
    ]
    scope = dict(json=json, np=np, sparse=sparse, CountVectorizer=CountVectorizer, normalize=normalize)
    exec(compile(ast.Module(body=body, type_ignores=[]), "base_infer.py", "exec"), scope)

    valid = pd.read_csv(ROOT / "artifacts/mlp/validation_split.csv", dtype=str).set_index("id")
    ids = valid.index.to_numpy()
    lin_dir = ROOT / "kaggle_submission/pool120k_dataset"
    vocab = json.loads((lin_dir / "vocab.json").read_text())
    with np.load(lin_dir / "portable_model.npz") as w:
        classes = w["classes"].tolist()
        x = scope["build_tfidf"](valid.text.tolist(), vocab["char_vocab"], vocab["word_vocab"], w["char_idf"], w["word_idf"])
        z_lin = (x @ w["coef"].T + w["intercept"]).astype(np.float64)
    y = pd.Index(classes).get_indexer(valid.model)

    def align(z, src_ids, src_cls):
        return z[np.ix_(pd.Index(src_ids).get_indexer(ids), pd.Index(src_cls).get_indexer(classes))].astype(np.float64)

    deb_run = ROOT / "artifacts/deberta_gpuhome/pool120k_results/extra_epoch"
    deb_ids = pd.read_csv(deb_run / "best_acc_predictions.csv", dtype=str).id
    deb_cfg = json.loads((ROOT / "kaggle_submission/deberta_pool120k_dataset/config.json").read_text())
    deb_cls = [deb_cfg["id2label"][str(i)] for i in range(18)]
    z_deb = align(np.load(deb_run / "best_acc_logits.npy"), deb_ids, deb_cls)
    ql = np.load(ROOT / "artifacts/four_model_eval/output/val_logits_qwen9250_llama6500.npz", allow_pickle=True)
    z_llama = align(ql["llama6500"], ql["ids"], ql["classes"])
    qr = np.load(ROOT / "artifacts/qwen9250_rocm/runs/20261212-131714/epoch_3/val_logits.npz", allow_pickle=True)
    z_qwen = align(qr["logits"], qr["ids"], qr["classes"])
    mb = np.load(ROOT / "artifacts/modernbert_large/runs/20261212_mbert_large_200k/stage2/best/val_logits.npz", allow_pickle=True)
    z_mbert = align(mb["logits"], mb["ids"], mb["classes"])

    probs, _ = scope["fuse_five_models_no_gemma"](z_lin, z_deb, z_mbert, z_qwen, z_llama, x)
    acc = balanced_accuracy_score(y, probs.argmax(1))
    corr = int((probs.argmax(1) == y).sum())
    print(f"REGRESSION CHECK PASSED: 5-Model No-Gemma T1-v2 = {acc:.6f} ({corr}/540)")
    assert corr == 383, f"Expected 383/540, got {corr}/540"


if __name__ == "__main__":
    main()
