"""Train a shared classifier adapter on an external 18-class corpus."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from train_qlora import (
    SEED, TARGET_MODULES, base_model, collate, encode, loss_for_trainer,
    metrics_for_trainer, read_csv, write_json,
)


class TextDataset:
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return dict(self.features[index], labels=int(self.labels[index]))


class ResumeLearningRate(TrainerCallback):
    def __init__(self, target):
        self.target = target

    def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
        if not state.global_step:
            raise ValueError("--resume-lr requires a saved optimizer checkpoint")
        current = lr_scheduler.get_last_lr()[0]
        if current <= 0:
            raise ValueError("Cannot rescale a nonpositive learning rate")
        scale = self.target / current
        lr_scheduler.base_lrs = [rate * scale for rate in lr_scheduler.base_lrs]
        lr_scheduler._last_lr = [rate * scale for rate in lr_scheduler.get_last_lr()]
        for group, rate in zip(optimizer.param_groups, lr_scheduler.get_last_lr()):
            group["initial_lr"] *= scale
            group["lr"] = rate
        print(f"Resumed at step {state.global_step}, learning rate {current:.8g} -> {self.target:.8g}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-family", choices=["qwen3", "gemma3"], default="qwen3")
    for name in ("pool", "train", "folds", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=8)
    parser.add_argument("--pooling", choices=["last", "mean"], default="last")
    parser.add_argument("--resume-lr", type=float, help="Override current LR while retaining the cosine schedule")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expected one CUDA GPU")
    args.out.mkdir(parents=True, exist_ok=True)

    train = read_csv(args.train)
    folds = read_csv(args.folds).set_index("id", verify_integrity=True)
    val = train[folds.loc[train.id, "fold"].to_numpy() == "0"]
    pool = read_csv(args.pool)
    classes = sorted(train.model.unique())
    if (len(classes) != 18 or set(pool.model) != set(classes) or not pool.id.is_unique
            or pool.id.isin(train.id).any() or pool.text.isin(train.text).any()):
        raise ValueError("Invalid pool coverage, duplicate IDs or overlaps with official data")

    set_seed(SEED)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_dataset = TextDataset(encode(pool.text.tolist(), tokenizer),
                                pd.Categorical(pool.model, categories=classes).codes)
    val_dataset = TextDataset(encode(val.text.tolist(), tokenizer),
                              pd.Categorical(val.model, categories=classes).codes)
    model = base_model(args.model, tokenizer, classes, dtype, training=True, pooling=args.pooling,
                       model_family=args.model_family)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=TARGET_MODULES, modules_to_save=["score"], bias="none",
    ))
    model.print_trainable_parameters()
    checkpoints = args.out / "checkpoints"
    update_count = (len(pool) + 15) // 16
    print(f"External training {len(pool)} rows, {update_count} optimizer steps, one epoch", flush=True)
    settings = TrainingArguments(
        output_dir=str(checkpoints), num_train_epochs=1, learning_rate=1.5e-4,
        lr_scheduler_type="cosine", warmup_ratio=0.02, optim="adamw_torch",
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=16 // args.batch,
        per_device_eval_batch_size=8, bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=250, save_strategy="steps", save_steps=250,
        save_total_limit=1, logging_steps=25, logging_first_step=True, disable_tqdm=True, report_to=[],
        group_by_length=True, seed=SEED, data_seed=SEED, label_names=["labels"],
    )
    trainer = Trainer(
        model=model, args=settings, train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=lambda examples: collate(examples, tokenizer),
        compute_metrics=metrics_for_trainer, compute_loss_func=loss_for_trainer,
        callbacks=[ResumeLearningRate(args.resume_lr)] if args.resume_lr is not None else None,
    )
    checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(args.out / "adapter"))
    write_json(args.out / "adapter/pooling.json", {"pooling": args.pooling})
    result = {"pooling": args.pooling, "model_family": args.model_family,
              "rows": len(pool), "optimizer_steps": trainer.state.global_step,
              "history": trainer.state.log_history, "official_fold0": trainer.evaluate()}
    write_json(args.out / "metrics.json", result)


if __name__ == "__main__":
    main()
