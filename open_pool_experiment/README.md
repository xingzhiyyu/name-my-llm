# Open Pool expansion experiment

Public dataset: https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool
Publisher release v18, Kaggle version 20, CC BY-SA 4.0. Download provenance and SHA256 are in `../data_sources/open_pool/kaggle_v18/download_manifest.json`. The publisher metadata is retained beside it. The downloaded clean main file contains 245,586 passages from 71 sources across all 18 model labels. The unverified Gemini file is excluded.

## Compute destination

User-selected SSH: `ssh -i ~/.ssh/gpu_remote_key 13581@192.168.5.2`. Remote project: `D:\name-llm-open-pool`. Existing Python: `D:\dl-env\Scripts\python.exe`; CUDA PyTorch 2.9.1, RTX 3070 Ti Laptop 8GB. The host has 16GB RAM and was already using most of it. No unrelated processes are stopped. Only this experiment's obsolete workers were stopped when replacing the serial cache builder.

All feature preparation, fitting, clustering, hyperparameter selection, geometry projection and inference run remotely. Local work downloads public data, transfers files, and renders figures from saved coordinates. The remote helper never reads or uploads SSH private-key contents.

## Design

Keep the original official train 2,159 / validation 540 split unchanged. Keep the existing text-cluster grouped internal split (1,678 fit / 481 probes), based only on training text. No prompt identifier enters feature extraction, clustering or classification. Prompt IDs are used only for fixed-split isolation checks and grouped uncertainty evaluation.

Fit word+character TF-IDF (50k char 2–5 grams + 30k word 1–2 grams, min_df=2, sublinear TF) on the official fitting texts only. Freeze vocabulary and IDF when transforming pool and evaluation texts. Use float32 sparse, disk-backed 2,048-row shards. Do not use `match_weight`, `style_score`, source, route, or official-train similarity fields as inputs or sample weights. Audit normalized exact-text overlap and conflicting pool labels before fitting.

Matched 2x2 ablation: official-only vs official+pool, each with alpha=0 vs alpha=1 centroid subtraction. Training has 120 text-only centroids; the unlabeled evaluation batch independently fits 30 centroids. Initial small-batch centroids use three seeded CUDA Lloyd starts; augmented centroids refine over the entire fitting+pool corpus for two streaming Lloyd passes. This is a transductive batch experiment, not independent single-text prediction. The large-data arm holds cluster count at 120 to keep its exact full-dimensional centroids memory-bounded; it does not scale to roughly 13k dense centroids.

The head is still linear multinomial softmax. CUDA sparse batching changes the optimizer from the earlier sklearn L-BFGS fit to Adam, so re-run official-only controls are required. Learning rate .03; objective is source-mixed cross entropy plus .5*lambda*||W||². Pool classes are inverse-count weighted, and official examples replay in every augmented minibatch. Multiple shards are mixed before batching to avoid label-sorted source blocks.

Development only: balanced 1,000 pool rows per label (18,000). Search lambda in {3e-5,1e-4}, pool loss share in {.25,.5,.75}, and alpha in {0,1}, plus official-only controls. Use internal balanced accuracy, then macro F1, to pick each arm. Original 540 labels never select settings. Final augmented fits use all 245,586 approved pool rows for eight passes. Official-only fits use 400 steps.

## Reproduction

`remote.py` uploads/downloads files and invokes the specified host. `audit.py` prepares clean pool and pilot; `prepare.py` prepares official sparse matrices and GPU centroids; `cache_worker.py`/`parallel_cache.py` complete the full cache with four bounded-memory workers. `gpu_linear.py --dev-only` selects configs; full `gpu_linear.py` refits/evaluates all four arms. `pipeline.py` waits for ready inputs then runs full training and `analyze_remote.py`. Use `launch.py <job> <script> ...` with an active SSH session, and `status.py <job>` to inspect receipts/logs. Windows OpenSSH can terminate detached children when a session closes; this launcher keeps its SSH session alive.

`analyze_remote.py` chooses the augmented plotting model from development scores only, computes a 5,000-resample paired bootstrap over the 30 official validation prompts, and fits one shared t-SNE to supervised score vectors. Training plots include all 2,159 official fitting examples plus 100 randomly selected pool examples per class (1,800), not the full 245k cloud. All 540 validation points are shown. Labels color the plot; the learned score representation itself is supervised.

`render_local.py` renders downloaded coordinates and invokes `plot_error_flows.py --root ...` for the18 per-model incoming/outgoing error summaries.

## Limits

The original validation has been viewed repeatedly during earlier project work; it is a comparison set, not a fresh blind test. The publisher's cleanup also references official training characteristics. The experiment ignores the pool's learned matching weights, but cannot undo that dataset-level design. A paired prompt bootstrap covers evaluation sampling, not training-seed variability or provenance uncertainty. Data and model labels are public-source claims, not independently re-generated here.
