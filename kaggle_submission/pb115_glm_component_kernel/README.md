# PB115 GLM detector evaluation

Private Kaggle reproduction based on `mathleteutd/name-that-llm-pb115-coverage-sibling-odds` (Apache-2.0). It retains the upstream attribution and adds PB115 feature checks plus the upstream GLM likelihood smoke path. The paired feature data is `lumibee/ntl-prefixb-full-115` (CC0-1.0).

The public source notebook reports a successful 0.725 leaderboard score. Its source allocates 7 hours to the base stack and a hard stop at 8.8 hours for GLM work under Kaggle's 9-hour competition rerun ceiling. The GLM timing constants are calibrated at 160,097 rows. This private saved-version run uses the 3-row public preview, so it checks input availability and smoke paths; it does not establish a fresh full hidden-test runtime.
