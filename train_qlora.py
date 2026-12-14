"""Run the Fold 0 gate or finish five-fold Qwen3 QLoRA classification."""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from safetensors.torch import load_file
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
from transformers.trainer_utils import get_last_checkpoint
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3ForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

SEED = 42
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RELOAD_TOLERANCE = 1e-3


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


def write_json(path, contents):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def encode(texts, tokenizer):
    features = []
    truncated = 0
    for start in range(0, len(texts), 128):
        batch = tokenizer(texts[start:start + 128], add_special_tokens=False,
                          truncation=False, return_attention_mask=False)["input_ids"]
        for ids in batch:
            if not ids:
                ids = [tokenizer.eos_token_id]
            if len(ids) > 1024:
                ids = ids[:768] + ids[-256:]
                truncated += 1
            features.append({"input_ids": ids})
    print(f"Tokenized {len(features)} rows, truncated {truncated}", flush=True)
    return features


class MeanSequenceClassification:
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, **kwargs,
    ):
        if attention_mask is None or attention_mask.ndim != 2:
            raise ValueError("Mean pooling requires a two-dimensional token attention mask")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        mask = attention_mask.unsqueeze(-1).to(dtype=torch.bool)
        hidden = outputs.last_hidden_state
        summed = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        count = mask.sum(dim=1).clamp_min(1)
        logits = self.score((summed / count).to(dtype=hidden.dtype))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits.float(), labels)
        return SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )


class Qwen3ForMeanSequenceClassification(MeanSequenceClassification, Qwen3ForSequenceClassification):
    pass


def base_model(model_path, tokenizer, classes, dtype, training=False, pooling="last",
               model_family="qwen3"):
    model_class = AutoModelForSequenceClassification
    if pooling == "mean":
        if model_family == "gemma3":
            from transformers.models.gemma3.modeling_gemma3 import Gemma3TextForSequenceClassification

            class Gemma3ForMeanSequenceClassification(
                MeanSequenceClassification, Gemma3TextForSequenceClassification,
            ):
                pass

            model_class = Gemma3ForMeanSequenceClassification
        else:
            model_class = Qwen3ForMeanSequenceClassification
    model = model_class.from_pretrained(
        model_path,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id={name: index for index, name in enumerate(classes)},
        pad_token_id=tokenizer.pad_token_id,
        use_cache=False,
        dtype=dtype,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        ),
        device_map={"": 0},
    )
    # Match PEFT's non-quantized parameter dtypes during both training and reload.
    return prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=training,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )


def collate(examples, tokenizer):
    features = [{"input_ids": example["input_ids"]} for example in examples]
    result = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    if "labels" in examples[0]:
        result["labels"] = torch.tensor([example["labels"] for example in examples], dtype=torch.long)
    return result


@torch.inference_mode()
def batch_logits(model, batch, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return model(**{name: tensor.to("cuda") for name, tensor in batch.items()}).logits.float().cpu()


def predict(model, features, tokenizer, batch_size, dtype):
    model.eval()
    lengths = np.array([len(example["input_ids"]) for example in features])
    order = np.argsort(lengths, kind="stable")
    logits = np.empty((len(features), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = collate([features[i] for i in rows], tokenizer)
        logits[rows] = batch_logits(model, batch, dtype).numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite inference logits")
    return logits


def row_predictions(out, rows, classes, logits, probabilities):
    frame = rows.reset_index(drop=True).copy()
    frame["predicted"] = np.asarray(classes)[probabilities.argmax(axis=1)]
    scores = pd.DataFrame(
        np.concatenate([logits, probabilities], axis=1),
        columns=[f"logit_{name}" for name in classes] + [f"prob_{name}" for name in classes],
    )
    pd.concat([frame, scores], axis=1).to_csv(out, index=False)


def classifier_metrics(actual, predicted, num_classes):
    cm = np.bincount(
        num_classes * np.asarray(actual, dtype=np.int64) + predicted,
        minlength=num_classes**2,
    ).reshape(num_classes, num_classes)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(num_classes), where=denom != 0)
    return float(np.trace(cm) / cm.sum()), float(f1.mean()), cm


def loss_for_trainer(outputs, labels, num_items_in_batch=None):
    # Qwen3's classification forward does not use Trainer's accumulation-window size.
    logits = outputs.logits.float()
    if num_items_in_batch is None:
        return torch.nn.functional.cross_entropy(logits, labels)
    return torch.nn.functional.cross_entropy(logits, labels, reduction="sum") / num_items_in_batch


def metrics_for_trainer(result):
    logits, labels = result
    return {"accuracy": float(np.mean(labels == logits.argmax(axis=1)))}


def train_fold(args, fold, train, fold_ids, features, labels, tokenizer, classes, dtype):
    directory = args.out / f"fold_{fold}"
    adapter = directory / "adapter"
    metrics_file = directory / "metrics.json"
    if metrics_file.exists():
        return json.loads(metrics_file.read_text())

    set_seed(SEED + fold)
    train_idx = np.flatnonzero(fold_ids != fold)
    val_idx = np.flatnonzero(fold_ids == fold)
    training = [dict(features[i], labels=int(labels[i])) for i in train_idx]
    validation = [dict(features[i], labels=int(labels[i])) for i in val_idx]
    model = base_model(args.model, tokenizer, classes, dtype, training=True, pooling=args.pooling)
    if args.init_adapter:
        metadata = args.init_adapter / "pooling.json"
        given = json.loads(metadata.read_text())["pooling"] if metadata.exists() else "last"
        if given != args.pooling:
            raise ValueError(f"Warm-start adapter uses {given} pooling, requested {args.pooling}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=TARGET_MODULES, modules_to_save=["score"], bias="none",
        ))
    model.print_trainable_parameters()

    settings = TrainingArguments(
        output_dir=str(directory / "checkpoints"),
        num_train_epochs=3, learning_rate=1.5e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.05, optim="adamw_torch",
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=16 // args.batch,
        per_device_eval_batch_size=args.infer_batch,
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="accuracy", greater_is_better=True,
        logging_steps=10, disable_tqdm=True, report_to=[], group_by_length=True,
        seed=SEED + fold, data_seed=SEED + fold, label_names=["labels"],
    )
    trainer = Trainer(
        model=model, args=settings, train_dataset=training, eval_dataset=validation,
        data_collator=lambda examples: collate(examples, tokenizer),
        compute_metrics=metrics_for_trainer, compute_loss_func=loss_for_trainer,
    )
    checkpoint = get_last_checkpoint(settings.output_dir) if Path(settings.output_dir).exists() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("Trainer did not select a best checkpoint")
    history = trainer.state.log_history
    best_checkpoint = trainer.state.best_model_checkpoint
    model.eval()
    # Keep the exact padded tensors fixed, including a longest validation row.
    sorted_val = sorted(val_idx, key=lambda i: len(features[i]["input_ids"]))
    probe_ids = [sorted_val[0], sorted_val[len(sorted_val) // 2], sorted_val[-1]]
    probe = collate([features[i] for i in probe_ids], tokenizer)
    before = batch_logits(model, probe, dtype)
    trainer.save_model(str(adapter))
    write_json(adapter / "pooling.json", {"pooling": args.pooling})
    head = model.get_base_model().score.modules_to_save["default"].weight.detach().cpu()
    weights = load_file(adapter / "adapter_model.safetensors")
    saved_head = next((weight for key, weight in weights.items() if key.endswith(".score.weight")), None)
    if saved_head is None or not torch.equal(head, saved_head):
        raise RuntimeError("The trained score.weight is missing or differs in the adapter checkpoint")
    del trainer, model, weights, saved_head, head
    gc.collect()
    torch.cuda.empty_cache()

    model = PeftModel.from_pretrained(base_model(args.model, tokenizer, classes, dtype, pooling=args.pooling), adapter)
    model.eval()
    after = batch_logits(model, probe, dtype)
    max_error = (before - after).abs().max().item()
    np.savez(directory / "reload_logits.npz", ids=train.id.iloc[probe_ids].to_numpy(dtype=str),
             before=before.numpy(), after=after.numpy())
    print(f"Fold {fold} adapter reload max absolute logit difference {max_error:.8g}", flush=True)
    if not np.isfinite(max_error) or max_error >= RELOAD_TOLERANCE:
        raise RuntimeError(f"Fold {fold} reload failed the logit tolerance")

    logits = predict(model, [features[i] for i in val_idx], tokenizer, args.infer_batch, dtype)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    probabilities = torch.from_numpy(logits).softmax(dim=1).numpy()
    pred, actual = logits.argmax(axis=1), labels[val_idx]
    val_accuracy, macro_f1, cm = classifier_metrics(actual, pred, len(classes))
    support = cm.sum(axis=1)
    recall = np.divide(cm.diagonal(), support, out=np.full(len(classes), np.nan), where=support > 0)
    worst = [
        {"model": classes[i], "accuracy": float(recall[i]), "correct": int(cm[i, i]),
         "support": int(support[i])}
        for i in np.argsort(recall, kind="stable")[:5] if support[i]
    ]
    pd.DataFrame(cm, index=classes, columns=classes).rename_axis("actual").to_csv(directory / "confusion.csv")
    row_predictions(directory / "oof.csv", train.iloc[val_idx][["id", "model"]], classes, logits, probabilities)
    metrics = {
        "fold": fold, "pooling": args.pooling, "val_rows": len(val_idx), "val_accuracy": val_accuracy,
        "macro_f1": macro_f1,
        "reload_max_abs_error": max_error, "worst_classes": worst,
        "best_checkpoint": best_checkpoint, "history": history,
    }
    if fold == 0:
        baseline = json.loads(args.baseline.read_text())
        baseline_pred = read_csv(args.baseline.with_suffix(".csv"))
        if (baseline_pred.id.tolist() != train.id.iloc[val_idx].tolist()
                or baseline_pred.model.tolist() != train.model.iloc[val_idx].tolist()):
            raise RuntimeError("Fold 0 baseline rows or labels do not match QLoRA validation")
        if baseline["accuracy"] != float((baseline_pred.model == baseline_pred.predicted).mean()):
            raise RuntimeError("Fold 0 baseline accuracy does not match its predictions")
        metrics["baseline"] = baseline
        threshold = max(baseline["accuracy"], args.min_fold0_accuracy)
        metrics["advance_accuracy_threshold"] = threshold
        metrics["advance"] = val_accuracy > threshold
    write_json(metrics_file, metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"},
                     ensure_ascii=False), flush=True)
    return metrics


def ensemble(args, tokenizer, classes, dtype):
    test = read_csv(args.test)
    sample = pd.read_parquet(args.sample) if args.sample.suffix == ".parquet" else read_csv(args.sample)
    if test.id.duplicated().any() or sample.id.duplicated().any() or set(test.id) != set(sample.id):
        raise ValueError("Test and submission template must contain the same unique IDs")
    if list(sample.columns) != ["id", "model"]:
        raise ValueError("Unexpected Kaggle submission schema")
    test = test.set_index("id").loc[sample.id].reset_index()
    features = encode(test.text.tolist(), tokenizer)
    shape = (len(test), len(classes))
    logits_sum, probs_sum = np.zeros(shape), np.zeros(shape)
    for fold in range(5):
        model = PeftModel.from_pretrained(
            base_model(args.model, tokenizer, classes, dtype, pooling=args.pooling), args.out / f"fold_{fold}/adapter"
        )
        logits = predict(model, features, tokenizer, args.infer_batch, dtype)
        logits_sum += logits
        probs_sum += torch.from_numpy(logits).softmax(dim=1).numpy()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    logits, probabilities = logits_sum / 5, probs_sum / 5
    row_predictions(args.out / "test_predictions.csv", test[["id"]], classes, logits, probabilities)
    submission = test[["id"]].assign(model=np.asarray(classes)[probabilities.argmax(axis=1)])
    submission.to_csv(args.out / "submission.csv", index=False)
    oof = pd.concat([read_csv(args.out / f"fold_{fold}/oof.csv") for fold in range(5)])
    oof = oof.set_index("id", verify_integrity=True).loc[read_csv(args.train).id].reset_index()
    oof.to_csv(args.out / "oof.csv", index=False)
    actual = pd.Categorical(oof.model, categories=classes).codes
    predicted = pd.Categorical(oof.predicted, categories=classes).codes
    accuracy, macro_f1, _ = classifier_metrics(actual, predicted, len(classes))
    write_json(args.out / "ensemble_metrics.json", {
        "oof_accuracy": accuracy,
        "oof_macro_f1": macro_f1,
        "test_rows": len(test),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    for name in ("train", "folds", "baseline", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--init-adapter", type=Path, help="Warm start from an Open Pool adapter")
    parser.add_argument("--min-fold0-accuracy", type=float, default=0.0)
    parser.add_argument("--pooling", choices=["last", "mean"], default="last")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--infer-batch", type=int, default=8)
    parser.add_argument("--finish", action="store_true", help="Run folds 1–4 and test inference after Fold 0 passes")
    args = parser.parse_args()
    if args.finish and (args.test is None or args.sample is None):
        parser.error("--finish requires --test and --sample")
    if args.infer_batch < 1 or torch.cuda.device_count() != 1:
        parser.error("Expected a positive inference batch size and exactly one visible CUDA GPU")

    train = read_csv(args.train)
    folds = read_csv(args.folds).set_index("id", verify_integrity=True)
    if train.id.duplicated().any() or set(train.id) != set(folds.index) or set(folds.fold) != set("01234"):
        raise ValueError("Fold assignment must cover each training ID once with folds 0–4")
    fold_ids = folds.loc[train.id, "fold"].to_numpy(dtype=int)
    classes = sorted(train.model.unique().tolist())
    if len(classes) != 18:
        raise ValueError(f"Expected 18 labels, found {len(classes)}")
    labels = pd.Categorical(train.model, categories=classes).codes
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "run.json"
    run = {"model": args.model, "classes": classes, "dtype": str(dtype), "batch": args.batch,
           "train_ids": train.id.tolist(), "fold_assignment": fold_ids.tolist()}
    if args.pooling != "last":
        run["pooling"] = args.pooling
    if args.init_adapter:
        run["init_adapter"] = str(args.init_adapter.resolve())
    if args.min_fold0_accuracy:
        run["min_fold0_accuracy"] = args.min_fold0_accuracy
    if config_file.exists() and json.loads(config_file.read_text()) != run:
        raise RuntimeError("Existing output directory was initialized with a different configuration")
    if not config_file.exists():
        write_json(config_file, run)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    features = encode(train.text.tolist(), tokenizer)
    fold0 = train_fold(args, 0, train, fold_ids, features, labels, tokenizer, classes, dtype)
    if not args.finish:
        return
    if not (fold0.get("advance") and fold0["reload_max_abs_error"] < RELOAD_TOLERANCE):
        raise SystemExit("Fold 0 gate closed. Remaining folds and test inference were skipped.")
    for fold in range(1, 5):
        train_fold(args, fold, train, fold_ids, features, labels, tokenizer, classes, dtype)
    ensemble(args, tokenizer, classes, dtype)


if __name__ == "__main__":
    main()
