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

ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
HOLDOUT_PROMPTS = ['p011', 'p013', 'p018', 'p026', 'p053', 'p054', 'p059', 'p063', 'p067', 'p069', 'p070', 'p071', 'p080', 'p081', 'p089', 'p094', 'p097', 'p098', 'p102', 'p107', 'p108', 'p113', 'p116', 'p121', 'p124', 'p126', 'p128', 'p133', 'p142', 'p145']

def find_input(filename, parent):
    matches = [p for p in INPUT.rglob(filename) if parent in p.parts]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one {filename} from {parent}, found {matches}')
    return matches[0]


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
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--no-truncation', action='store_true')
    parser.add_argument('--freeze-layers', type=int, default=0)
    parser.add_argument('--resume-from')
    parser.add_argument('--encoder-lr', type=float, default=3e-5)
    parser.add_argument('--head-lr', type=float, default=2e-4)
    parser.add_argument('--output', default='artifacts/deberta_mixed')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if device.type != 'cuda' or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This run requires a Tesla T4.')
    print('GPU:', torch.cuda.get_device_name(0), 'visible:', torch.cuda.device_count(), flush=True)
    official = pd.read_csv(find_input('train.csv', 'name-that-llm'), dtype={'id': str})
    holdout = official.prompt_id.isin(HOLDOUT_PROMPTS)
    train, valid = official.loc[~holdout].copy(), official.loc[holdout].copy()
    assert len(train) == 2159 and len(valid) == 540
    labels = sorted(train.model.unique())
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    train['origin'] = 'official'
    if args.pool_per_class:
        pool = pd.read_parquet(find_input('ntl_open_pool.parquet', 'name-that-llm-open-pool'),
                               columns=['id', 'text', 'model'])
        assert len(pool) == 245586 and set(pool.model) == set(labels)
        pool = pool[~pool.text.isin(pd.concat([train.text, valid.text]))]
        pool = pool.groupby('model').sample(n=args.pool_per_class, random_state=42)
        train = pd.concat([train, pool.assign(origin='open_pool')], ignore_index=True)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    train[['id', 'model', 'origin']].to_csv(out / 'training_rows.csv', index=False)
    label_ids = {name: i for i, name in enumerate(labels)}
    local = args.resume_from or 'microsoft/deberta-v3-base'
    model_options = {'local_files_only': True} if args.resume_from else {
        'revision': '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'}
    tokenizer = AutoTokenizer.from_pretrained(local, use_fast=False, **model_options)
    model = AutoModelForSequenceClassification.from_pretrained(
        local, **model_options, num_labels=len(labels),
        label2id=label_ids, id2label=dict(enumerate(labels)),
    )
    model.deberta.embeddings.requires_grad_(False)
    for layer in model.deberta.encoder.layer[:args.freeze_layers]:
        layer.requires_grad_(False)
    model.to(device)

    def encode(frame):
        options = {'truncation': False}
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
    scaler = torch.amp.GradScaler('cuda')
    steps = len(loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(steps * .05)), steps)
    print('Longest training sequence:', max(len(row['input_ids']) for row in train_records), flush=True)
    print(f'{device}: {len(train)} train, {len(valid)} validation, {steps} updates', flush=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0
        train_correct = 0
        for step, rows in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in rows.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(**batch)
            loss = outputs.loss
            train_correct += int(outputs.logits.detach().argmax(1).eq(batch['labels']).sum().item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([*top, *head], 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            total_loss += loss.item() * len(rows['labels'])
            if step == 1 or step % 25 == 0:
                print(f'epoch {epoch} step {step}/{len(loader)} loss {loss.item():.3f}', flush=True)
        model.eval()
        probs = []
        with torch.inference_mode():
            for rows in validation:
                batch = {key: value.to(device) for key, value in rows.items() if key != 'labels'}
                probs.append(model(**batch).logits.softmax(-1).cpu().numpy())
        probs = np.vstack(probs)
        y = valid.model.map(label_ids).to_numpy()
        pred = probs.argmax(1)
        result = {'epoch': epoch, 'accuracy': accuracy_score(y,pred), 'macro_f1': f1_score(y,pred,average='macro'),
                  'correct': int((y==pred).sum()), 'train_loss': total_loss/len(train),
                  'validation_loss': log_loss(y,probs,labels=list(range(len(labels)))),
                  'train_counts': train.origin.value_counts().to_dict(), 'device': str(device),
                  'max_length': None,
                  'train_online_accuracy': train_correct/len(train), 'batch_size': args.batch_size,
                  'frozen_layers': args.freeze_layers, 'encoder_lr': args.encoder_lr, 'head_lr': args.head_lr}
        checkpoint = out / f'epoch_{epoch}'
        checkpoint.mkdir(exist_ok=True)
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        valid.assign(predicted_model=np.asarray(labels)[pred]).to_csv(out / 'predictions.csv',index=False)
        (out / 'metrics.json').write_text(json.dumps(result,indent=2))
        (checkpoint / 'metrics.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
