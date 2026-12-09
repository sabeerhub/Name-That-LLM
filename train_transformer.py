"""Fine-tune a transformer (DeBERTa-v3-small by default) for Name That LLM.
Honest CV: StratifiedGroupKFold by prompt_id (test prompts are unseen).
Saves OOF probabilities incrementally per fold so partial results survive.
Usage:
  python train_transformer.py --model microsoft/deberta-v3-small --epochs 3 --folds 0,1,2,3,4
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

torch.set_num_threads(4)


class TextDataset(Dataset):
    def __init__(self, texts, labels, tok, max_len=256):
        self.enc = tok(list(texts), truncation=True, max_length=max_len,
                       padding=False, return_tensors=None)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "label": int(self.labels[i])}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn, labels = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * (maxlen - n))
        attn.append(b["attention_mask"] + [0] * (maxlen - n))
        labels.append(b["label"])
    return (torch.tensor(input_ids), torch.tensor(attn), torch.tensor(labels))


def evaluate(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for input_ids, attn, _ in loader:
            out = model(input_ids=input_ids.to(device), attention_mask=attn.to(device))
            probs.append(torch.softmax(out.logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="deberta-small")
    ap.add_argument("--pool-sample", type=int, default=0,
                    help="extra Open Pool rows (stratified) added to TRAIN only")
    args = ap.parse_args()

    device = torch.device("cpu")
    tr = pd.read_csv("train.csv")
    le = LabelEncoder().fit(tr["model"])
    y = le.transform(tr["model"])
    groups = tr["prompt_id"].values
    texts = tr["text"].values
    n_classes = len(le.classes_)

    # optional Open Pool rows for training only (never validation)
    pool_texts = pool_y = None
    if args.pool_sample > 0:
        import gc as _gc
        df = pd.read_parquet("open-pool/ntl_open_pool.parquet")
        for col in ["flag_near_train_prompt", "flag_train_prompt_regen"]:
            if col in df.columns:
                df = df[~df[col].astype(bool)]
        if "max_cos_train" in df.columns:
            df = df[df["max_cos_train"].fillna(0) < 0.85]
        df = df[df["model"].isin(le.classes_)]
        df = df[df["text"].str.len() > 100]
        per = args.pool_sample // n_classes
        parts = []
        for m, g in df.groupby("model"):
            parts.append(g.sample(n=min(per, len(g)), random_state=args.seed))
        df = pd.concat(parts).sample(frac=1, random_state=args.seed)
        pool_texts = df["text"].values
        pool_y = le.transform(df["model"])
        print(f"pool sample for training: {len(df)} rows", flush=True)
        del df
        _gc.collect()
    tag = args.tag
    oof_path = f"oof_{tag}.npy"
    if os.path.exists(oof_path):
        oof = np.load(oof_path)
        done = set(json.loads(open(f"oof_{tag}_done.json").read())) if os.path.exists(f"oof_{tag}_done.json") else set()
    else:
        oof = np.zeros((len(tr), n_classes), dtype=np.float32)
        done = set()

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    fold_list = [int(f) for f in args.folds.split(",") if f != ""]
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(texts, y, groups)):
        if fold not in fold_list or fold in done:
            continue
        print(f"\n=== fold {fold} ({args.model}, epochs={args.epochs}) ===", flush=True)
        t0 = time.time()
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=n_classes)
        model.to(device)
        train_ds = TextDataset(texts[tr_idx], y[tr_idx], tok, args.max_len)
        if pool_texts is not None:
            pool_ds = TextDataset(pool_texts, pool_y, tok, args.max_len)
            train_ds = torch.utils.data.ConcatDataset([pool_ds, train_ds])
        val_ds = TextDataset(texts[va_idx], y[va_idx], tok, args.max_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                  collate_fn=lambda b: collate(b, pad_id))
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                                collate_fn=lambda b: collate(b, pad_id))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = len(train_loader) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        loss_fn = nn.CrossEntropyLoss()
        best_acc, best_state = -1.0, None
        for ep in range(args.epochs):
            model.train()
            tot_loss, nb = 0.0, 0
            for step, (input_ids, attn, labels) in enumerate(train_loader):
                out = model(input_ids=input_ids.to(device), attention_mask=attn.to(device))
                loss = loss_fn(out.logits, labels.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                tot_loss += loss.item()
                nb += 1
                if (step + 1) % 50 == 0:
                    print(f"  ep{ep} step {step+1}/{len(train_loader)} loss {tot_loss/nb:.4f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
            probs = evaluate(model, val_loader, device)
            acc = balanced_accuracy_score(y[va_idx], probs.argmax(axis=1))
            print(f"  fold {fold} epoch {ep}: val balanced_acc={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if acc > best_acc:
                best_acc, best_state = acc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        # final eval with best checkpoint
        model.load_state_dict(best_state)
        probs = evaluate(model, val_loader, device)
        acc = balanced_accuracy_score(y[va_idx], probs.argmax(axis=1))
        print(f"fold {fold} BEST val balanced_acc={acc:.4f} in {time.time()-t0:.0f}s", flush=True)
        oof[va_idx] = probs
        done.add(fold)
        np.save(oof_path, oof)
        json.dump(sorted(done), open(f"oof_{tag}_done.json", "w"))
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    have = [i for i in range(len(tr)) if np.abs(oof[i]).sum() > 0]
    if len(have) == len(tr):
        print(f"\n{tag} FULL OOF balanced accuracy: {balanced_accuracy_score(y, oof.argmax(axis=1)):.4f}")
    else:
        print(f"\n{tag} partial OOF ({len(have)}/{len(tr)} rows): "
              f"{balanced_accuracy_score(y[have], oof[have].argmax(axis=1)):.4f}")


if __name__ == "__main__":
    main()
