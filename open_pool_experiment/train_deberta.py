"""Partially fine-tune local DeBERTa on official text and balanced Open Pool text."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]


class LengthBatches:
    def __init__(self, records, batch_size):
        ordered = sorted(range(len(records)), key=lambda i: len(records[i]['input_ids']))
        self.batches = [ordered[i:i+batch_size] for i in range(0, len(ordered), batch_size)]
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return (self.batches[i] for i in self.rng.permutation(len(self)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-per-class', type=int, default=100)
    parser.add_argument('--max-length', type=int, default=160)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--no-truncation', action='store_true')
    parser.add_argument('--freeze-layers', type=int, default=8)
    parser.add_argument('--resume-from')
    parser.add_argument('--encoder-lr', type=float, default=2e-5)
    parser.add_argument('--head-lr', type=float, default=1e-4)
    parser.add_argument('--output', default='artifacts/deberta_mixed')
    parser.add_argument('--train-csv', type=Path, default=ROOT / 'artifacts/mlp/train_split.csv')
    parser.add_argument('--validation-csv', type=Path, default=ROOT / 'artifacts/mlp/validation_split.csv')
    parser.add_argument('--pos-tokens', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--save-final-only', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    train = pd.read_csv(args.train_csv, dtype={'id': str})
    valid = pd.read_csv(args.validation_csv, dtype={'id': str})
    labels = sorted(train.model.unique())
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    train['origin'] = 'official'
    if args.pool_per_class:
        pool = pd.read_parquet(ROOT / 'data_sources/open_pool_v18/ntl_open_pool.parquet',
                               columns=['id', 'text', 'model'])
        assert set(pool.model) == set(labels)
        pool = pool[~pool.text.isin(pd.concat([train.text, valid.text]))]
        pool = pool.groupby('model').sample(n=args.pool_per_class, random_state=42)
        train = pd.concat([train, pool.assign(origin='open_pool')], ignore_index=True)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    train[['id', 'model', 'origin']].to_csv(out / 'training_rows.csv', index=False)
    label_ids = {name: i for i, name in enumerate(labels)}
    local = ROOT / (args.resume_from or '.model_cache/deberta-v3-base')
    tokenizer = AutoTokenizer.from_pretrained(local, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        local, local_files_only=True, num_labels=len(labels),
        label2id=label_ids, id2label=dict(enumerate(labels)),
    )
    if args.pos_tokens:
        anchors = {'[VERB]': 'verb', '[NOUN]': 'noun', '[ADJ]': 'adjective'}
        source_ids = {token: tokenizer(word, add_special_tokens=False)['input_ids']
                      for token, word in anchors.items()}
        tokenizer.add_special_tokens({'additional_special_tokens': list(anchors)})
        model.resize_token_embeddings(len(tokenizer))
        embedding = model.get_input_embeddings().weight
        with torch.no_grad():
            for token, ids in source_ids.items():
                embedding[tokenizer.convert_tokens_to_ids(token)] = embedding[ids].mean(0)
    model.deberta.embeddings.requires_grad_(False)
    for layer in model.deberta.encoder.layer[:args.freeze_layers]:
        layer.requires_grad_(False)
    model.to(device)

    def encode(frame):
        options = {'truncation': False} if args.no_truncation else {
            'truncation': True, 'max_length': args.max_length}
        tokens = tokenizer(frame.text.tolist(), **options)
        limit = model.config.max_position_embeddings
        longest = max(map(len, tokens['input_ids']))
        if longest > limit:
            raise ValueError(f'Text has {longest} tokens, beyond the model context limit {limit}')
        return [{**{name: values[i] for name, values in tokens.items()},
                 'labels': label_ids[label]} for i, label in enumerate(frame.model)]

    def collate(rows):
        target = torch.tensor([r['labels'] for r in rows])
        batch = tokenizer.pad([{k: v for k, v in r.items() if k != 'labels'} for r in rows],
                              padding=True, pad_to_multiple_of=8, return_tensors='pt')
        return {**batch, 'labels': target}

    train_records = encode(train)
    loader = DataLoader(train_records, batch_sampler=LengthBatches(train_records, args.batch_size),
                        collate_fn=collate)
    validation = DataLoader(encode(valid), batch_size=args.batch_size, collate_fn=collate)
    top = [p for p in model.deberta.parameters() if p.requires_grad]
    head = [p for name, p in model.named_parameters() if not name.startswith('deberta.')]
    optimizer = torch.optim.AdamW([{'params': top, 'lr': args.encoder_lr}, {'params': head, 'lr': args.head_lr}],
                                  weight_decay=.01)
    steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(steps * .05)), steps)
    print('Longest training sequence:', max(len(row['input_ids']) for row in train_records), flush=True)
    print(f'{device}: {len(train)} train, {len(valid)} validation, {steps} updates', flush=True)
    history = []
    bf16 = args.bf16 and device.type == 'cuda' and torch.cuda.is_bf16_supported()
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0
        train_correct = 0
        for step, rows in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in rows.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                outputs = model(**batch)
                loss = outputs.loss
            train_correct += int(outputs.logits.detach().argmax(1).eq(batch['labels']).sum().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*top, *head], 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(rows['labels'])
            if step == 1 or step % 25 == 0:
                print(f'epoch {epoch} step {step}/{len(loader)} loss {loss.item():.3f}', flush=True)
        model.eval()
        probs = []
        with torch.inference_mode():
            for rows in validation:
                batch = {key: value.to(device) for key, value in rows.items() if key != 'labels'}
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    probs.append(model(**batch).logits.float().softmax(-1).cpu().numpy())
        probs = np.vstack(probs)
        y = valid.model.map(label_ids).to_numpy()
        pred = probs.argmax(1)
        result = {'epoch': epoch, 'accuracy': accuracy_score(y,pred), 'macro_f1': f1_score(y,pred,average='macro'),
                  'correct': int((y==pred).sum()), 'train_loss': total_loss/len(train),
                  'validation_loss': log_loss(y,probs,labels=list(range(len(labels)))),
                  'train_counts': train.origin.value_counts().to_dict(), 'device': str(device),
                  'num_labels': len(labels), 'bf16': bf16,
                  'max_length': None if args.no_truncation else args.max_length,
                  'train_online_accuracy': train_correct/len(train), 'batch_size': args.batch_size,
                  'frozen_layers': args.freeze_layers, 'encoder_lr': args.encoder_lr, 'head_lr': args.head_lr}
        checkpoint = out / f'epoch_{epoch}'
        if not args.save_final_only or epoch == args.epochs:
            checkpoint.mkdir(exist_ok=True)
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            (checkpoint / 'metrics.json').write_text(json.dumps(result,indent=2))
        history.append(result)
        pd.DataFrame(history).to_csv(out / 'epoch_history.csv', index=False)
        valid.assign(predicted_model=np.asarray(labels)[pred]).to_csv(out / 'predictions.csv',index=False)
        (out / 'metrics.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
