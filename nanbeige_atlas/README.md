# Nanbeige 3B Open Pool experiment

This is an independent conditional language model inspired by ATLAS. It trains on the
200,000 cleaned Open Pool passages only. The 18-way route is the known author at
training time and a candidate author at inference. No prompt ID is a model input.

## Reproduction

Use a dedicated working directory, as prepare.py and train.py write files there.
Copy the three Python files here, the three parquet files and clean_200k_report.json
from gemma4_12b_a10/data, and artifacts/public_oof/oof__q38r4__oof.npz into it.
The public Qwen predictions are used in evaluation only.
Put Nanbeige/Nanbeige4-3B-Base config.json, model.safetensors and tokenizer.json
in base/. The scripts verify the model weights and parquet files with SHA-256.
The Windows run uses Python 3.13.1, PyTorch 2.9.1+cu128, transformers 5.24.1,
accelerate 1.16.0, bitsandbytes 0.51.0, tokenizers, numpy, pandas and pyarrow.

    python -u prepare.py
    python -u train.py

The default microbatch is 2, accumulated to 16 passages per update for 12,500 updates.
Rerunning train.py in the same directory resumes from resume.pt. Keep MICRO, data,
base and training code unchanged on resume. Training uses NF4 with BF16 computation,
eight learned prefix vectors per class and rank-16 shared A, per-author B on Q/V
projections. The objective is the mean per-passage causal token loss with EOS,
truncating to 383 text tokens. Only the prefix and low-rank matrices are updated.

## Interpretation

At steps 100, 1000 and 5000, quick_*.npz compares raw likelihoods on ambiguous
Qwen OOF top-two pairs (gap below 1.75) from the fixed 540-row validation set.
This is a diagnostic, not the calibrated ensemble score. At the end evaluate.py
scores all 18 routes, fits pair-specific likelihood contrasts on the separate
2,159 official calibration rows and evaluates the 540 validation rows at weight
0.4 with clipping at 8. This replay covers all families without the public
pipeline's specialized class exclusions. It is not a Kaggle leaderboard score.

## RTX 3090 run

Use a fresh folder for the full BF16 base. The original Windows NF4 checkpoint
remains separate. Copy the same verified files and scripts as above. Create an
env virtual environment with system packages, CUDA PyTorch, transformers,
accelerate, pandas and pyarrow. The 3090 instance has Python 3.12, PyTorch
2.12.1+cu130, transformers 5.24.1 and accelerate 1.16.0.

    env/bin/python test_bf16.py
    nohup bash run_3090.sh >> train.log 2>&1 </dev/null &

The launcher uses a lock, offline base loading, 16 tokenizer threads, a BF16
frozen base and FP32 adapters. Decoder checkpointing is off. The frozen output
head still uses activation checkpointing in chunks of 384 tokens. Up to 16
passages fit in one microbatch, capped at 3,136 padded tokens including prefixes.
Long groups split into smaller microbatches while the optimizer always updates
on 16 passages. Relaunch the same script to resume after an interruption.
The weight file is pinned by SHA-256 in train.py. Check train.log and metrics.json
for completion. Results and checkpoints remain in the run folder.

## Colab A100 experiment

Keep the Nanbeige4-3B-Base checkpoint, cleaned 200k training rows, single epoch,
optimizer, per-update batch of 16 and evaluation unchanged. ATLAS_WIDE=1 changes
the target modules to Q/K/V/O and MLP down_proj. The projection list is taken
from the published [ATLAS bundle](https://www.kaggle.com/datasets/harshitakumari256/ntl-atlas-bundle)
by harshitakumari256 (CC BY-SA 4.0). This experiment retains our original
no-dropout setup. Hardware, microbatch splitting and numerical kernels can differ.

Run setup_colab.py in the chosen Colab A100 session. The working directory is
/content/nb3_wide. Put the five data files listed above plus train.py, prepare.py,
evaluate.py, run_a100.sh, quick_report.py and test_bf16.py in it. After base.log
ends in BASE_READY run launch_colab.py with colab exec. It uses the same locked
entry point for resume. Keep the original 3090 outputs in a separate directory.

To compare raw 18-way predictions run .venv/bin/python nanbeige_atlas/compare_oof.py
from the project root. It checks the public atlas_config.json and oof_all.parquet
in artifacts/nanbeige_atlas/wide and aligns by validation ID and label name.
The public q38r4 file is the Qwen3.8-27B candidate generator, distinct from
the Qwen3-4B ATLAS likelihoods. Reranking uses 2,159 calibration examples.
Do not interpret an improved replay as a standalone score or leaderboard gain.
