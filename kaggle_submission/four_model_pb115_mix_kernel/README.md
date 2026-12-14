# S6500 PB115 Mix

Uses the S6500 Fable return pipeline with Qwen, Llama, DeBERTa and TF-IDF.
On the same GLM candidates, add 0.05 times the full PB115 log-probability vector
after the existing GLM and Fable adjustments. Rebalance all rows with 30 Sinkhorn
iterations for batches of 100 or more. This assumes roughly uniform class counts.
The original four-model fallback and 40% scoring cap remain in place.

Run from the project root with the extracted lumibee/ntl-prefixb-full-115 dataset.

```sh
.venv/bin/python kaggle_submission/four_model_pb115_mix_kernel/evaluate.py /private/tmp/pb115_dataset
```

| PB115 coverage | Fable BA 540 | Mix BA 540 | Fable BA 436 | Mix BA 436 |
|---|---|---|---|---|
| 10% | .72222 | .72407 | .72598 | .72668 |
| 20% | .73333 | .73889 | .73914 | .74421 |
| 30% | .73333 | .74259 | .73914 | .74848 |
| 40% | .73333 | .74259 | .73914 | .74848 |

The 436 rows exclude the LLM checkpoint selection fold. Both metrics use the
same 540-row batch for transductive inference. Fusion weights were explored on
this validation set, so neither result is an independent estimate. The feature
cache and GPU runtime on the hidden test set have not been verified end to end.
See the notebook for source credits.
