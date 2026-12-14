# Four-model T1-v2 S6500 + PB115

The base is the S6500 four-model submission (ref 59686891). PB115 adds 0.30 times its GLM marginal log odds to the two GLM columns of the base log probabilities after global Sinkhorn. Candidates are the top 40% by total GLM probability, capped by the runtime budget. The two GLM scores use the public 115-feature definition and an 18-class standardised logistic regression (C=0.025).

PB115 feature data: https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115 (CC0). Token scoring, feature extraction, and time budgeting are adapted from https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds (Apache-2.0), with the GLM runner from estopadilla and the GGUF mirrors from tbn12321.

The 540-row validation comparison uses cached base logits and precomputed PB115 features. The 436-row subset excludes rows in the LLM checkpoint selection fold. The 9-hour scoring window is measured from notebook startup, with the optional PB115 worker stopped by 8.8 hours. The original four-model predictions are written first and used if PB115 cannot finish. Full hidden-set runtime has yet to be measured.
