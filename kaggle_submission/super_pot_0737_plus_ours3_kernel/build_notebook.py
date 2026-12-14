"""Build the combined Kaggle notebook:
  Base: kozykappa/ntl-atlas-pair-review-0-737-baseline (0.737 Public LB + ATLAS family pair review)
  Upgrades:
    1) kirilltym's verified GLM_OFFSET = 0.50 in v1_stage.py (+9 net answers on 2,699 replay, 0s runtime)
    2) Our 3 strongest orthogonal models injected into Stage-1 infer.py LP (BEFORE GSQ/Native/Sinkhorn/GLM/Kimi/CLM/ATLAS):
       - ModernBERT-large 395M S2E6 (bidirectional encoder, 50k BPE, w=1.5, T=3.67 + SimKNN)
       - Qwen8B-Depth S2 (Qwen3-8B instruct, 6-layer gated depth pooling + cosine head, 68.15% BA, w=2.5, T=1.15 + SimKNN)
       - Llama-3.1-8B Mean S6750 (reuses /tmp/llama-3.1/8b hot cache, w=1.5, T=1.034 + SimKNN)
    3) Commit-time 3-row GPU smoke test (runs ONLY during FAST_COMMIT preview, never during competition rerun)
       verifying all 39 Kaggle mounts + live GPU inference of all 3 custom models + v1_stage.py --glm-offset.
"""

import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "artifacts/public_top_kernels/kozykappa_ntl-atlas-pair-review-0-737-baseline"
SRC_NB = SRC_DIR / "ntl-atlas-pair-review-0-737-baseline.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

OUT_DIR = Path(__file__).resolve().parent
OUT_NB = OUT_DIR / "super_pot_0737_plus_ours3.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
OURS_RUNNERS = OUT_DIR / "ours_runners.py"


def _src(cell) -> str:
    return "".join(cell.get("source", []))


def _set_src(cell, text: str) -> None:
    cell["source"] = [line + "\n" for line in text.splitlines()[:-1]] + (
        [text.splitlines()[-1]] if text.splitlines() else []
    )
    if text.endswith("\n") and cell["source"]:
        cell["source"][-1] += "\n"


def _make_code_cell(text: str) -> dict:
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [],
    }
    _set_src(cell, text)
    return cell


def _make_md_cell(text: str) -> dict:
    cell = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [],
    }
    _set_src(cell, text)
    return cell


def _find_cell(cells, needle: str) -> int:
    hits = [i for i, c in enumerate(cells) if needle in _src(c)]
    assert len(hits) == 1, f"Expected exactly 1 cell matching {needle!r}, got {hits}"
    return hits[0]


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    cells = copy.deepcopy(nb["cells"])

    # Clear saved outputs from source notebook so our pushed notebook is clean
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    # 1. Update header markdown cell (Cell 0)
    header_md = (
        "# Name That LLM | 0.737 ATLAS + Kimi + GLM Offset 0.50 + Our 3 Orthogonal Models\n\n"
        "Combines the verified **0.737 public-LB** pipeline (`kozykappa` ATLAS family pair review + Kimi-K3 INT3 + "
        "Streamed GLM-5.3 INT4/Flash PB115 + GPT-4 Class-Tagged LM + 6 LoRA24/Encoder models + GSQ 27B + Native Qwen3-8B + "
        "Exact $2^{18}$ Prompt DP) with:\n"
        "1. `kirilltym`'s verified **`GLM_OFFSET = 0.50`** in `v1_stage.py` (+9 net answers on 2,699 replay, 0s runtime).\n"
        "2. Our **3 strongest orthogonal models** injected into Stage-1 `infer.py` (SimKNN-centered, optional + agreement-guarded, ~15 min total on 2xT4):\n"
        "   - **ModernBERT-large 395M S2E6** (bidirectional encoder, 50k BPE, 200k clean pool + 6-ep official FT, `w=1.5`)\n"
        "   - **Qwen8B-Depth S2** (Qwen3-8B instruct, 6-layer gated depth pooling + cosine head, 68.15% BA single model, `w=2.5`)\n"
        "   - **Llama-3.1-8B Mean S6750** (masked mean pooling, reuses hot `/tmp/llama-3.1/8b` cache, `w=1.5`)\n"
    )
    _set_src(cells[0], header_md)

    # 2. Cell 3: Add GLM_OFFSET = 0.50 right after GLM_ALPHA = 0.55
    i3 = _find_cell(cells, "GLM_ALPHA = 0.55")
    s3 = _src(cells[i3])
    assert "GLM_OFFSET" not in s3
    s3 = s3.replace("GLM_ALPHA = 0.55\n", "GLM_ALPHA = 0.55\nGLM_OFFSET = 0.50\n", 1)
    _set_src(cells[i3], s3)

    # 3. Cell 14: Add our 3 datasets + Qwen3-8B instruct model to KaggleInputs.SOURCES
    i14 = _find_cell(cells, "class KaggleInputs:")
    s14 = _src(cells[i14])
    old_ds_anchor = '            "jinghengwu/ntl-glm53-iq3xxs-segs-b",\n'
    new_ds_anchor = (
        old_ds_anchor
        + '            "xingzhiyu111/name-that-llm-modernbert-large-s2e6",\n'
        + '            "xingzhiyu111/name-that-llm-qwen8b-depth-s2",\n'
        + '            "xingzhiyu111/name-that-llm-llama31-mean-s6750",\n'
    )
    assert old_ds_anchor in s14
    s14 = s14.replace(old_ds_anchor, new_ds_anchor, 1)

    old_ms_anchor = '            "qwen-lm/qwen-3/Transformers/8b-base/1",\n'
    new_ms_anchor = old_ms_anchor + '            "qwen-lm/qwen-3/Transformers/8b/1",\n'
    assert old_ms_anchor in s14
    s14 = s14.replace(old_ms_anchor, new_ms_anchor, 1)
    _set_src(cells[i14], s14)

    # 4. Cell 16: Resolve paths for B8_INST, OURS_MBERT, OURS_QDEPTH, OURS_LLAMA
    i16 = _find_cell(cells, 'B8 = model_dir("/qwen-3/", "/8b-base/")')
    s16 = _src(cells[i16])
    old_b8 = '    B8 = model_dir("/qwen-3/", "/8b-base/")\n'
    new_b8 = (
        old_b8
        + '    B8_INST = next(\n'
        + '        os.path.dirname(c)\n'
        + '        for c in configs\n'
        + '        if "/qwen-3/" in c.lower() and "/8b/" in c.lower() and "8b-base" not in c.lower() and "embedding" not in c.lower()\n'
        + '    )\n'
        + '    OURS_MBERT = os.path.dirname(first("/kaggle/input/**/name-that-llm-modernbert-large-s2e6/model.safetensors"))\n'
        + '    OURS_QDEPTH = os.path.dirname(first("/kaggle/input/**/name-that-llm-qwen8b-depth-s2/head.pt"))\n'
        + '    OURS_LLAMA = os.path.dirname(first("/kaggle/input/**/name-that-llm-llama31-mean-s6750/pooling.json"))\n'
    )
    assert old_b8 in s16
    s16 = s16.replace(old_b8, new_b8, 1)

    old_print = '        DEB=DEB,\n'
    new_print = (
        old_print
        + '        B8_INST=B8_INST,\n'
        + '        OURS_MBERT=OURS_MBERT,\n'
        + '        OURS_QDEPTH=OURS_QDEPTH,\n'
        + '        OURS_LLAMA=OURS_LLAMA,\n'
    )
    assert old_print in s16
    s16 = s16.replace(old_print, new_print, 1)
    _set_src(cells[i16], s16)

    # 5. Patch infer.py to register ours_mbert, ours_qdepth, ours_llama_mean + SimKNN + agreement guard
    i_inf = _find_cell(cells, "%%writefile infer.py")
    s_inf = _src(cells[i_inf])
    old_runners = 'RUNNERS = {"l24": run_l24, "enc": run_enc}\n'
    new_runners = (
        'from ours_runners import build_simknn_graph, run_ours_mbert, run_ours_qdepth, run_ours_llama_mean\n'
        '_OURS_SIM_GRAPH = None\n\n'
        'def _get_ours_sim_graph():\n'
        '    global _OURS_SIM_GRAPH\n'
        '    if _OURS_SIM_GRAPH is None:\n'
        '        _OURS_SIM_GRAPH = build_simknn_graph(test.text.tolist(), log=log)\n'
        '    return _OURS_SIM_GRAPH\n\n'
        'def _run_ours(fn):\n'
        '    def _wrap(spec):\n'
        '        log(spec["type"], spec["name"])\n'
        '        LP[spec["name"]] = fn(spec, test.text.values, LABELS, _get_ours_sim_graph(), log=log)\n'
        '    return _wrap\n\n'
        'RUNNERS = {\n'
        '    "l24": run_l24,\n'
        '    "enc": run_enc,\n'
        '    "ours_mbert": _run_ours(run_ours_mbert),\n'
        '    "ours_qdepth": _run_ours(run_ours_qdepth),\n'
        '    "ours_llama_mean": _run_ours(run_ours_llama_mean),\n'
        '}\n'
    )
    assert old_runners in s_inf
    s_inf = s_inf.replace(old_runners, new_runners, 1)

    old_tot = 'tot = sum(LP.values())\n'
    new_tot = (
        '# Agreement sanity check for our custom orthogonal members vs public LP blend\n'
        '_pub_keys = [k for k in LP if not k.startswith("ours_")]\n'
        '_ours_keys = [k for k in list(LP) if k.startswith("ours_")]\n'
        'if _pub_keys and _ours_keys:\n'
        '    _pub_pred = sum(LP[k] for k in _pub_keys).argmax(1)\n'
        '    for _ok in _ours_keys:\n'
        '        _ag = float((LP[_ok].argmax(1) == _pub_pred).mean())\n'
        '        log(f"agreement {_ok} vs public base: {_ag:.3f}")\n'
        '        if len(test) >= 100 and _ag < 0.45:\n'
        '            log(f"DROPPING {_ok}: agreement {_ag:.3f} < 0.45")\n'
        '            del LP[_ok]\n'
        'tot = sum(LP.values())\n'
    )
    assert old_tot in s_inf
    s_inf = s_inf.replace(old_tot, new_tot, 1)
    _set_src(cells[i_inf], s_inf)

    # 6. Patch Cell 34: add our 3 models to MODELS + pass --optional_deadline
    i34 = _find_cell(cells, '{"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},')
    s34 = _src(cells[i34])

    # Place ours_llama_mean right after ll8v5 (while /tmp/llama-3.1/8b is hot in OS page cache!)
    old_ll8 = '            "name": "ll8v5",\n'
    assert old_ll8 in s34
    ll8_end_anchor = '            "dp": True,\n        },\n        {\n            "name": "n14b_clean",'
    assert ll8_end_anchor in s34
    new_ll8_end = (
        '            "dp": True,\n'
        '        },\n'
        '        {\n'
        '            "name": "ours_llama_mean",\n'
        '            "type": "ours_llama_mean",\n'
        '            "path": BL,\n'
        '            "adapter": OURS_LLAMA,\n'
        '            "w": 1.5,\n'
        '            "bs": 8,\n'
        '            "temp": 1.034,\n'
        '            "optional": True,\n'
        '        },\n'
        '        {\n'
        '            "name": "n14b_clean",'
    )
    s34 = s34.replace(ll8_end_anchor, new_ll8_end, 1)

    old_deb = '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n'
    new_deb = (
        old_deb
        + '        {\n'
        + '            "name": "ours_mbert",\n'
        + '            "type": "ours_mbert",\n'
        + '            "ckpt": OURS_MBERT,\n'
        + '            "w": 1.5,\n'
        + '            "bs": 16,\n'
        + '            "max_len": 512,\n'
        + '            "temp": 3.67,\n'
        + '            "optional": True,\n'
        + '        },\n'
        + '        {\n'
        + '            "name": "ours_qdepth",\n'
        + '            "type": "ours_qdepth",\n'
        + '            "path": B8_INST,\n'
        + '            "adapter": OURS_QDEPTH,\n'
        + '            "w": 2.5,\n'
        + '            "bs": 8,\n'
        + '            "temp": 1.15,\n'
        + '            "optional": True,\n'
        + '        },\n'
    )
    assert old_deb in s34
    s34 = s34.replace(old_deb, new_deb, 1)

    old_nd = '        "--native_deadline",\n        str(NB_T0 + RUN_LIMIT_S),\n'
    new_nd = (
        old_nd
        + '        "--optional_deadline",\n'
        + '        str(NB_T0 + RUN_LIMIT_S - 9600),\n'
    )
    assert old_nd in s34
    s34 = s34.replace(old_nd, new_nd, 1)
    _set_src(cells[i34], s34)

    # 7. Patch v1_stage.py with kirilltym's verified GLM_OFFSET = 0.50
    i_v1 = _find_cell(cells, "%%writefile v1_stage.py")
    s_v1 = _src(cells[i_v1])

    old_chd = "def compute_hybrid_delta(\n"
    new_chd = (
        "def adjust_glm(logits, labels, amount):\n"
        '    """Subtract the same log-odds offset from both GLMs on paired rows only."""\n'
        "    if not np.isfinite(amount) or amount < 0:\n"
        '        raise ValueError("Expected a finite, nonnegative offset")\n'
        '    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]\n'
        "    out = logits.copy()\n"
        "    out[:, glm] -= amount\n"
        "    return out\n\n\n"
        + old_chd
    )
    assert old_chd in s_v1
    s_v1 = s_v1.replace(old_chd, new_chd, 1)

    old_mh = '        "--marg-href", type=float, default=0.90, help="reference entropy for 3-way marginal term"\n    )\n'
    new_mh = (
        old_mh
        + "    ap.add_argument(\n"
        + '        "--glm-offset",\n'
        + "        type=float,\n"
        + "        default=0.0,\n"
        + '        help="Shared penalty in units of the three-way scale, for paired 115-feature rows",\n'
        + "    )\n"
    )
    assert old_mh in s_v1
    s_v1 = s_v1.replace(old_mh, new_mh, 1)

    old_zlp = "    zl_post = zl.copy()\n    zl_post[sel] = zl[sel] + delta\n"
    new_zlp = (
        "    zl_post = zl.copy()\n"
        '    offset = a.glm_offset * cal_info["w3"] if ll_m3_override is not None else 0.0\n'
        "    zl_post[sel] = adjust_glm(zl[sel] + delta, labels, offset)\n"
    )
    assert old_zlp in s_v1
    s_v1 = s_v1.replace(old_zlp, new_zlp, 1)

    old_rr = "        ramped_rows=int(np.count_nonzero(ramp)),\n"
    new_rr = old_rr + "        family_log_odds_offset=float(offset),\n"
    assert old_rr in s_v1
    s_v1 = s_v1.replace(old_rr, new_rr, 1)
    _set_src(cells[i_v1], s_v1)

    # 8. Patch Cell 62 to pass --glm-offset repr(GLM_OFFSET) to v1_stage.py
    i62 = _find_cell(cells, '"--hybrid-alpha",\n            repr(GLM_ALPHA),')
    s62 = _src(cells[i62])
    old_ha = '            "--hybrid-alpha",\n            repr(GLM_ALPHA),\n'
    new_ha = old_ha + '            "--glm-offset",\n            repr(GLM_OFFSET),\n'
    assert old_ha in s62
    s62 = s62.replace(old_ha, new_ha, 1)
    _set_src(cells[i62], s62)

    # 9. Insert %%writefile ours_runners.py right before infer.py
    ours_code = "%%writefile ours_runners.py\n" + OURS_RUNNERS.read_text(encoding="utf-8")
    i_inf_now = _find_cell(cells, "%%writefile infer.py")
    cells.insert(i_inf_now, _make_code_cell(ours_code))
    cells.insert(
        i_inf_now,
        _make_md_cell(
            "### Our three orthogonal models (`ours_runners.py`)\n\n"
            "ModernBERT-large 395M S2E6, Qwen8B-Depth S2 (6-layer gated depth pooling on Qwen3-8B instruct), "
            "and Llama-3.1-8B Mean S6750 — all merged in-place without `peft`/`bitsandbytes` and SimKNN-centered."
        ),
    )

    # 10. Insert commit-time GPU smoke test right before the final validation cell
    #     Runs ONLY when FAST_COMMIT is True (3-row preview on Kaggle commit), NEVER on competition rerun!
    smoke_code = '''# Commit-time live GPU smoke test (FAST_COMMIT only — skipped completely on competition rerun).
# Verifies all 39 mounts + live GPU inference for all 3 custom models + v1_stage.py --glm-offset.
if FAST_COMMIT:
    import glob, os, subprocess, sys, time
    from pathlib import Path
    import numpy as np, pandas as pd

    _t0 = time.time()
    print("=== FAST_COMMIT SMOKE TEST: checking all 39 inputs + 3 custom models ===", flush=True)
    KaggleInputs.check()

    _cfgs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
    _b8_inst = next(
        os.path.dirname(c)
        for c in _cfgs
        if "/qwen-3/" in c.lower() and "/8b/" in c.lower() and "8b-base" not in c.lower() and "embedding" not in c.lower()
    )
    _bl = next(os.path.dirname(c) for c in _cfgs if "/llama-3-1-8b-base/" in c.lower())
    _mbert = os.path.dirname(glob.glob("/kaggle/input/**/name-that-llm-modernbert-large-s2e6/model.safetensors", recursive=True)[0])
    _qdepth = os.path.dirname(glob.glob("/kaggle/input/**/name-that-llm-qwen8b-depth-s2/head.pt", recursive=True)[0])
    _llama = os.path.dirname(glob.glob("/kaggle/input/**/name-that-llm-llama31-mean-s6750/pooling.json", recursive=True)[0])
    print("Resolved custom paths:", dict(B8_INST=_b8_inst, BL=_bl, MBERT=_mbert, QDEPTH=_qdepth, LLAMA=_llama), flush=True)

    _prev_texts = pd.read_csv(TEST_CSV, dtype={"id": str}).text.fillna("").tolist()
    from ours_runners import build_simknn_graph, run_ours_mbert, run_ours_qdepth, run_ours_llama_mean
    _sg = build_simknn_graph(_prev_texts)

    _lp_mb = run_ours_mbert({"ckpt": _mbert, "bs": 16, "max_len": 512, "temp": 3.67, "w": 1.5}, _prev_texts, VALID_LABELS, _sg)
    assert _lp_mb.shape == (len(_prev_texts), 18) and np.isfinite(_lp_mb).all()
    print("SMOKE ours_mbert top1:", [VALID_LABELS[i] for i in _lp_mb.argmax(1)], flush=True)

    _lp_qd = run_ours_qdepth({"path": _b8_inst, "adapter": _qdepth, "bs": 8, "temp": 1.15, "w": 2.5}, _prev_texts, VALID_LABELS, _sg)
    assert _lp_qd.shape == (len(_prev_texts), 18) and np.isfinite(_lp_qd).all()
    print("SMOKE ours_qdepth top1:", [VALID_LABELS[i] for i in _lp_qd.argmax(1)], flush=True)

    _lp_ll = run_ours_llama_mean({"path": _bl, "adapter": _llama, "bs": 8, "temp": 1.034, "w": 1.5}, _prev_texts, VALID_LABELS, _sg)
    assert _lp_ll.shape == (len(_prev_texts), 18) and np.isfinite(_lp_ll).all()
    print("SMOKE ours_llama_mean top1:", [VALID_LABELS[i] for i in _lp_ll.argmax(1)], flush=True)

    _chk = subprocess.run([sys.executable, "v1_stage.py", "--help"], capture_output=True, text=True, check=True)
    assert "--glm-offset" in _chk.stdout, "Missing --glm-offset in v1_stage.py!"
    _chk2 = subprocess.run([sys.executable, "-m", "py_compile", "infer.py", "ours_runners.py", "v1_stage.py"], check=True)
    print(f"=== FAST_COMMIT SMOKE TEST PASSED in {time.time() - _t0:.1f}s ===", flush=True)
'''
    i_val = _find_cell(cells, "result = validate_submission(OUT)")
    cells.insert(i_val, _make_code_cell(smoke_code))

    # Syntax-check EVERY code cell and every %%writefile payload!
    checked = 0
    for idx, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        src = _src(c)
        if src.startswith("%%writefile "):
            fname = src.splitlines()[0].split()[1]
            body = src.split("\n", 1)[1] if "\n" in src else ""
            if fname.endswith(".py"):
                ast.parse(body, filename=fname)
                checked += 1
        else:
            ast.parse(src, filename=f"cell_{idx}")
            checked += 1
    print(f"AST syntax-verified {checked} Python cells/modules cleanly!")

    nb["cells"] = cells
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote notebook: {OUT_NB} ({len(cells)} cells, {OUT_NB.stat().st_size // 1024} KB)")

    # Write kernel-metadata.json with distinct slug & title (<=50 chars, lowercase model frameworks)
    meta = json.loads(SRC_META.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta.pop("docker_image", None)
    meta.pop("keywords", None)
    meta["id"] = "xingzhiyu111/name-that-llm-0737-atlas-glm05-ours3"
    meta["title"] = "Name That LLM 0737 ATLAS GLM05 Ours3"
    meta["code_file"] = OUT_NB.name
    meta["is_private"] = "true"
    meta["enable_gpu"] = "true"
    meta["enable_tpu"] = "false"
    meta["enable_internet"] = "false"

    extra_ds = [
        "xingzhiyu111/name-that-llm-modernbert-large-s2e6",
        "xingzhiyu111/name-that-llm-qwen8b-depth-s2",
        "xingzhiyu111/name-that-llm-llama31-mean-s6750",
    ]
    for d in extra_ds:
        if d not in meta["dataset_sources"]:
            meta["dataset_sources"].append(d)

    extra_ms = ["qwen-lm/qwen-3/transformers/8b/1"]
    norm_ms = []
    for m in meta["model_sources"] + extra_ms:
        parts = m.split("/")
        if len(parts) == 5:
            parts[2] = parts[2].lower()
            m = "/".join(parts)
        if m not in norm_ms:
            norm_ms.append(m)
    meta["model_sources"] = norm_ms

    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    total_sources = (
        len(meta["dataset_sources"])
        + len(meta["kernel_sources"])
        + len(meta["model_sources"])
        + len(meta["competition_sources"])
    )
    print(
        f"Wrote metadata: {OUT_META} | total_sources={total_sources} "
        f"(ds={len(meta['dataset_sources'])}, ks={len(meta['kernel_sources'])}, "
        f"ms={len(meta['model_sources'])}, comp={len(meta['competition_sources'])})"
    )


if __name__ == "__main__":
    main()
