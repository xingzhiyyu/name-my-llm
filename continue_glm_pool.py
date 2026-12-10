"""Continue the GLM external phase, without fitting any official responses."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import train_glm_two_stage as core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-passes", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    core.USE_BF16 = True
    core.MICRO_BATCH = 8
    root = Path.cwd()
    out = root / "pool_continue"
    out.mkdir(exist_ok=True)
    external = pd.read_csv(root / "external.csv")
    official = pd.read_csv(root / "official_train.csv")
    train_devel = official[official.adapt_dev]
    _, probe_rows = train_test_split(
        external, test_size=1024, stratify=external.model, random_state=59)
    tokenizer = core.AutoTokenizer.from_pretrained(
        root / "base", use_fast=False, local_files_only=True)
    training = core.Encoded(external, tokenizer, 24)
    probe = core.Encoded(probe_rows, tokenizer, 12)
    dev = core.Encoded(train_devel, tokenizer, 8)
    model = core.initialize()
    core.restore(model, root / "external.pt")
    opt = core.optimizer(model, 8e-5, 3e-4)
    warmup = max(1, len(training) // 20)

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / (args.max_passes * len(training) - warmup))
        return 0.6 + 0.4 * (0.5 + 0.5 * np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    rows = []
    rng = np.random.default_rng(59)

    def observe(epoch, online_loss=None, online_accuracy=None):
        pool = core.metrics(probe.labels, core.predict(model, probe))
        holdout = core.metrics(dev.labels, core.predict(model, dev))
        entry = {"pass": epoch, "online_loss": online_loss, "online_accuracy": online_accuracy,
                 "probe_loss": pool["loss"], "probe_auc": pool["auc"],
                 "official_dev_loss": holdout["loss"], "official_dev_auc": holdout["auc"],
                 "encoder_lr": opt.param_groups[0]["lr"],
                 "head_lr": opt.param_groups[1]["lr"]}
        rows.append(entry)
        pd.DataFrame(rows).to_csv(out / "history.csv", index=False)
        print(json.dumps(entry), flush=True)

    observe(0)
    stalled = 0
    selected = 0
    reason = "pass budget"
    for epoch in range(1, args.max_passes + 1):
        loss, acc = core.train_epoch(model, training, opt, rng, "pool-only continuation",
                                     epoch, scheduler)
        torch.save(core.snapshot(model), out / f"pass_{epoch}.pt")
        observe(epoch, loss, acc)
        gain = rows[-2]["probe_loss"] - rows[-1]["probe_loss"]
        stalled = stalled + 1 if gain < .005 else 0
        if rows[-1]["probe_loss"] < rows[selected]["probe_loss"] - .005:
            selected = epoch
        clear_signal = rows[0]["probe_loss"] - rows[selected]["probe_loss"] >= .02
        if clear_signal and stalled >= 1:
            reason = "clear training improvement followed by a plateau"
            break
        if stalled >= 2:
            reason = "two passes without meaningful training improvement"
            break

    chosen = root / "external.pt" if selected == 0 else out / f"pass_{selected}.pt"
    core.restore(model, chosen)
    torch.save(core.snapshot(model), out / "selected.pt")
    test = pd.read_csv(root / "official_test.csv", dtype={"id": str})
    encoded = core.Encoded(test, tokenizer, 8)
    p = core.predict(model, encoded)
    test[["id", "prompt_id", "model"]].assign(p_flash=p).to_csv(out / "official_test_scores.csv", index=False)
    result = {"selected_pass": selected, "completed_passes": len(rows)-1, "stop_reason": reason,
              "rows_per_pass": len(external), "official_test": core.metrics(encoded.labels, p)}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
