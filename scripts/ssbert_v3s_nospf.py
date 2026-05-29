#!/usr/bin/env python3
# ssbert_v3s_nospf.py
#
# SS-BERT v3s without species embedding — Hsap single-species experiment.
#
# Architecture: identical to v3s except:
#   - No species embedding (tok_emb + pos_emb only)
#   - No species masking
#
# Input data: TSV files produced by extract_bed_seqs.py
#   columns: seq  task  label  (tab-separated, with header)
#
# Usage:
#   python scripts/ssbert_v3s_nospf.py \
#       --pos_tsv Hsap_experiments/pos_train_seqs.tsv \
#       --neg_tsv Hsap_experiments/neg_train_seqs.tsv \
#       --out_dir Hsap_experiments/model_nospf \
#       --d_model 512 --n_heads 8 --n_layers 6 --k 3 --max_len 400 \
#       --batch_size 512 --lr 3e-4 --epochs 50 --patience 8 \
#       --loss focal --focal_gamma 2.0 \
#       --scheduler cosine_warm --warmup_frac 0.05 \
#       --dropout 0.1 --weight_decay 0.01 --amp --logits sites

import argparse
import contextlib
import csv
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from setproctitle import setproctitle
from tqdm import tqdm

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError:
    roc_auc_score = None
    average_precision_score = None


# --------------------------
# Repro utilities
# --------------------------
def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------
# Data loading
# --------------------------
def read_tsv(path: str, label: int) -> List[Tuple[str, int, str]]:
    """Read extract_bed_seqs.py TSV. Returns list of (seq, label, task)."""
    examples: List[Tuple[str, int, str]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            seq  = row["seq"].strip().upper()
            task = row["task"].strip().lower()
            if task not in ("donor", "acceptor"):
                continue
            examples.append((seq, label, task))
    return examples


def dedup_examples(
    examples: List[Tuple[str, int, str]],
) -> Tuple[List[Tuple[str, int, str]], int]:
    seen = set()
    out  = []
    for ex in examples:
        key = (ex[0], ex[1], ex[2])  # (seq, label, task)
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out, len(examples) - len(out)


def stratified_split(
    examples: List[Tuple[str, int, str]],
    val_frac: float = 0.1,
    seed: int = 1337,
):
    rng = random.Random(seed)
    buckets: Dict[Tuple[int, str], list] = {}
    for ex in examples:
        key = (int(ex[1]), ex[2])  # (label, task)
        buckets.setdefault(key, []).append(ex)

    train, val = [], []
    for items in buckets.values():
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_frac)) if items else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# --------------------------
# k-mer tokenizer
# --------------------------
SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]


def build_kmer_vocab(k: int = 3) -> Dict[str, int]:
    bases = ["A", "C", "G", "T"]
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    idx = len(vocab)

    def rec(prefix: str, depth: int):
        nonlocal idx
        if depth == k:
            vocab[prefix] = idx
            idx += 1
            return
        for b in bases:
            rec(prefix + b, depth + 1)

    rec("", 0)
    return vocab


def kmerize(seq: str, k: int) -> List[str]:
    if len(seq) < k:
        return []
    return [seq[i: i + k] for i in range(0, len(seq) - k + 1)]


def encode_kmers(kmers: List[str], vocab: Dict[str, int]) -> List[int]:
    unk = vocab["[UNK]"]
    return [vocab.get(km, unk) for km in kmers]


# --------------------------
# Dataset + Batch
# --------------------------
@dataclass
class Batch:
    input_ids: torch.Tensor   # (B, L)
    attn_mask: torch.Tensor   # (B, L)
    tasks:     List[str]      # length B
    labels:    torch.Tensor   # (B,)


class SpliceDataset(Dataset):
    def __init__(
        self,
        examples: List[Tuple[str, int, str]],
        vocab: Dict[str, int],
        k: int = 3,
        max_len: int = 100,
    ):
        self.examples = examples
        self.vocab    = vocab
        self.k        = k
        self.max_len  = max_len
        self.pad_id   = vocab["[PAD]"]
        self.cls_id   = vocab["[CLS]"]
        self.sep_id   = vocab["[SEP]"]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        seq, y, task = self.examples[idx]

        kmers = kmerize(seq, self.k)
        ids   = [self.cls_id] + encode_kmers(kmers, self.vocab) + [self.sep_id]

        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
            ids[-1] = self.sep_id

        attn_mask = [1] * len(ids)
        pad_len   = self.max_len - len(ids)
        if pad_len > 0:
            ids       += [self.pad_id] * pad_len
            attn_mask += [0]           * pad_len

        return (
            torch.tensor(ids,       dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            task,
            torch.tensor(y, dtype=torch.float32),
        )


def collate_fn(batch) -> Batch:
    input_ids, attn_mask, tasks, labels = zip(*batch)
    return Batch(
        input_ids=torch.stack(input_ids, dim=0),
        attn_mask=torch.stack(attn_mask, dim=0),
        tasks=list(tasks),
        labels=torch.stack(labels, dim=0),
    )


# --------------------------
# Model (no species embedding)
# --------------------------
class SharedAttentionBranchedFFNLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attn_ln  = nn.LayerNorm(d_model)
        self.attn     = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.ln_donor    = nn.LayerNorm(d_model)
        self.ffn_donor   = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.ln_acceptor   = nn.LayerNorm(d_model)
        self.ffn_acceptor  = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask, task):
        residual = x
        x_norm   = self.attn_ln(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm,
                                key_padding_mask=key_padding_mask, need_weights=False)
        x = residual + self.attn_drop(attn_out)

        residual = x
        if task == "donor":
            x = residual + self.ffn_donor(self.ln_donor(x))
        else:
            x = residual + self.ffn_acceptor(self.ln_acceptor(x))
        return x


class SharedBackboneNoSpf(nn.Module):
    def __init__(self, vocab_size, max_len, d_model=128, n_heads=4,
                 n_layers=4, ff_mult=4, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        ff_dim = d_model * ff_mult
        self.layers = nn.ModuleList([
            SharedAttentionBranchedFFNLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.head_donor    = nn.Linear(d_model, 1)
        self.head_acceptor = nn.Linear(d_model, 1)

    def forward(self, input_ids, attn_mask, task, logits_mode="sites"):
        B, L = input_ids.shape
        pos  = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x    = self.tok_emb(input_ids) + self.pos_emb(pos)
        x    = self.dropout(x)

        key_padding_mask = (attn_mask == 0)
        for layer in self.layers:
            x = layer(x, key_padding_mask, task)

        if logits_mode == "CLS":
            rep = x[:, 0, :]

        elif logits_mode == "meanpool":
            mask_f = attn_mask.float().unsqueeze(-1)
            rep = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        elif logits_mode == "sites":
            # Windows are centered: GT/AG dinuc lives at seq[L_seq//2 - 1 : L_seq//2 + 1].
            # With CLS prepended and k=3 stride-1 kmers, the two tokens that span
            # the dinucleotide are at positions (L//2 - 1) and (L//2).
            c = L // 2
            rep = (x[:, c - 1, :] + x[:, c, :]) / 2.0
        else:
            raise ValueError(f"Unknown logits_mode: {logits_mode!r}")

        if task == "donor":
            return self.head_donor(rep).squeeze(-1)
        else:
            return self.head_acceptor(rep).squeeze(-1)


# --------------------------
# Loss
# --------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 3.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce  = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt   = targets * probs + (1 - targets) * (1 - probs)
        return ((1 - pt) ** self.gamma * bce).mean()


# --------------------------
# Evaluation
# --------------------------
@torch.no_grad()
def evaluate_task(model, loader, device, task, logits_mode, use_amp=False):
    model.eval()
    all_logits, all_labels = [], []
    amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
               if use_amp else contextlib.nullcontext())

    for batch in loader:
        idxs = [i for i, t in enumerate(batch.tasks) if t == task]
        if not idxs:
            continue
        input_ids = batch.input_ids[idxs].to(device)
        attn_mask = batch.attn_mask[idxs].to(device)
        labels    = batch.labels[idxs]
        with amp_ctx:
            logits = model(input_ids, attn_mask, task=task, logits_mode=logits_mode)
        all_logits.append(logits.detach().cpu().float().numpy())
        all_labels.append(labels.numpy())

    if not all_logits:
        return {}

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs  = sigmoid_np(logits)
    out    = {"acc@0.5": float(np.mean((probs >= 0.5) == (labels >= 0.5))),
              "n": int(labels.size), "pos": int(labels.sum())}
    if len(np.unique(labels)) > 1:
        if roc_auc_score is not None:
            out["roc_auc"] = float(roc_auc_score(labels, probs))
        if average_precision_score is not None:
            out["pr_auc"]  = float(average_precision_score(labels, probs))
    return out


# --------------------------
# Main
# --------------------------
def main():
    setproctitle("ssbert_v3s_nospf - cadwani")
    ap = argparse.ArgumentParser(
        description="SS-BERT v3s without species embedding."
    )
    ap.add_argument("--pos_tsv", required=True, help="Positive examples TSV from extract_bed_seqs.py")
    ap.add_argument("--neg_tsv", required=True, help="Negative examples TSV from extract_bed_seqs.py")
    ap.add_argument("--out_dir", type=str, default="model_nospf")

    ap.add_argument("--k",        type=int,   default=3)
    ap.add_argument("--max_len",  type=int,   default=400)
    ap.add_argument("--d_model",  type=int,   default=512)
    ap.add_argument("--n_heads",  type=int,   default=8)
    ap.add_argument("--n_layers", type=int,   default=6)
    ap.add_argument("--ff_mult",  type=int,   default=4)
    ap.add_argument("--dropout",  type=float, default=0.1)

    ap.add_argument("--batch_size",   type=int,   default=512)
    ap.add_argument("--epochs",       type=int,   default=50)
    ap.add_argument("--lr",           type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--val_frac",    type=float, default=0.1)
    ap.add_argument("--seed",        type=int,   default=1337)
    ap.add_argument("--num_workers", type=int,   default=0)

    ap.add_argument("--pos_weight",   type=float, default=None)
    ap.add_argument("--loss",         choices=["bce", "focal"], default="focal")
    ap.add_argument("--focal_gamma",  type=float, default=2.0)

    ap.add_argument("--scheduler",    choices=["none", "cosine_warm"], default="cosine_warm")
    ap.add_argument("--warmup_frac",  type=float, default=0.05)
    ap.add_argument("--patience",     type=int,   default=8)
    ap.add_argument("--amp",          action="store_true")
    ap.add_argument("--ckpt_name",    type=str,   default="best.pt")
    ap.add_argument("--logits",       choices=["CLS", "meanpool", "sites"], default="sites")

    args = ap.parse_args()

    run_t0 = time.perf_counter()
    set_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}  |  Logits: {args.logits}")
    pin = (device == "cuda")

    use_amp = args.amp and device == "cuda"
    if use_amp:
        print("AMP: bfloat16 autocast enabled")
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    # Load data
    print("Loading positive examples...", flush=True)
    pos_ex = read_tsv(args.pos_tsv, label=1)
    print(f"  {len(pos_ex):,} rows")
    print("Loading negative examples...", flush=True)
    neg_ex = read_tsv(args.neg_tsv, label=0)
    print(f"  {len(neg_ex):,} rows")

    all_examples = pos_ex + neg_ex
    all_examples, n_removed = dedup_examples(all_examples)
    print(f"After dedup: {len(all_examples):,} examples ({n_removed:,} removed)")

    if not all_examples:
        raise RuntimeError("No examples loaded. Check TSV files.")

    n_pos = sum(y for _, y, _ in all_examples)
    n_neg = len(all_examples) - n_pos
    print(f"pos={n_pos:,}  neg={n_neg:,}")

    train_ex, val_ex = stratified_split(all_examples, val_frac=args.val_frac, seed=args.seed)
    print(f"Train: {len(train_ex):,}  Val: {len(val_ex):,}")

    task_counts = {"donor": {"pos": 0, "neg": 0}, "acceptor": {"pos": 0, "neg": 0}}
    for _, y, task in train_ex:
        task_counts[task]["pos" if y == 1 else "neg"] += 1
    for task in ("donor", "acceptor"):
        tc = task_counts[task]
        print(f"  {task}: pos={tc['pos']:,}  neg={tc['neg']:,}")

    vocab = build_kmer_vocab(args.k)
    print(f"Vocab size (k={args.k}): {len(vocab)}")

    train_ds = SpliceDataset(train_ex, vocab=vocab, k=args.k, max_len=args.max_len)
    val_ds   = SpliceDataset(val_ex,   vocab=vocab, k=args.k, max_len=args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin,
                              collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=pin,
                              collate_fn=collate_fn, drop_last=False)

    model = SharedBackboneNoSpf(
        vocab_size=len(vocab), max_len=args.max_len,
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, ff_mult=args.ff_mult,
        dropout=args.dropout,
    ).to(device)

    if hasattr(torch, "compile"):
        model = torch.compile(model, fullgraph=False, dynamic=True)
        print("torch.compile enabled")

    if args.loss == "focal":
        criterion_donor    = FocalLoss(gamma=args.focal_gamma)
        criterion_acceptor = FocalLoss(gamma=args.focal_gamma)
        print(f"FocalLoss(gamma={args.focal_gamma})")
    else:
        def make_pw(task):
            if args.pos_weight is not None:
                pw = float(args.pos_weight)
            else:
                tc = task_counts[task]
                pw = np.sqrt(tc["neg"] / max(1, tc["pos"])) if tc["pos"] > 0 else 1.0
            return torch.tensor([pw], dtype=torch.float32, device=device)
        criterion_donor    = nn.BCEWithLogitsLoss(pos_weight=make_pw("donor"))
        criterion_acceptor = nn.BCEWithLogitsLoss(pos_weight=make_pw("acceptor"))
        print("BCEWithLogitsLoss")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        fused=(device == "cuda"),
    )

    total_steps = args.epochs * max(1, len(train_loader))
    if args.scheduler == "cosine_warm":
        warmup_steps = max(1, int(total_steps * args.warmup_frac))
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.05 + 0.5 * (1.0 - 0.05) * (1 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(f"cosine_warm: {warmup_steps} warmup / {total_steps} total steps")
    else:
        scheduler = None

    # Initial val
    init_d = evaluate_task(model, val_loader, device, "donor",    args.logits, use_amp)
    init_a = evaluate_task(model, val_loader, device, "acceptor", args.logits, use_amp)
    print(f"\nBefore training — donor: {init_d}")
    print(f"Before training — acceptor: {init_a}")

    best_val_score   = -1e9
    epochs_no_improve = 0
    global_step      = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches    = 0
        amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if use_amp else contextlib.nullcontext())

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False, unit="batch")
        for batch in pbar:
            donor_idxs = [i for i, t in enumerate(batch.tasks) if t == "donor"]
            acc_idxs   = [i for i, t in enumerate(batch.tasks) if t == "acceptor"]
            loss = torch.tensor(0.0, device=device)

            with amp_ctx:
                for task, idxs, criterion in [
                    ("donor",    donor_idxs, criterion_donor),
                    ("acceptor", acc_idxs,   criterion_acceptor),
                ]:
                    if not idxs:
                        continue
                    input_ids = batch.input_ids[idxs].to(device)
                    attn_mask = batch.attn_mask[idxs].to(device)
                    labels    = batch.labels[idxs].to(device)
                    logits    = model(input_ids, attn_mask, task=task, logits_mode=args.logits)
                    loss      = loss + criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            global_step  += 1
            running_loss += loss.item()
            n_batches    += 1

        train_loss = running_loss / max(1, n_batches)
        d_m = evaluate_task(model, val_loader, device, "donor",    args.logits, use_amp)
        a_m = evaluate_task(model, val_loader, device, "acceptor", args.logits, use_amp)
        d_pr = d_m.get("pr_auc", d_m.get("roc_auc", d_m.get("acc@0.5", 0.0)))
        a_pr = a_m.get("pr_auc", a_m.get("roc_auc", a_m.get("acc@0.5", 0.0)))
        score = (d_pr + a_pr) / 2.0

        print(f"\nEpoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  val_score={score:.4f}")
        print(f"  donor:    {d_m}")
        print(f"  acceptor: {a_m}")

        if score > best_val_score:
            best_val_score    = score
            epochs_no_improve = 0
            ckpt = {
                "args":        vars(args),
                "vocab":       vocab,
                "model_state": model.state_dict(),
            }
            out_path = os.path.join(args.out_dir, args.ckpt_name)
            torch.save(ckpt, out_path)
            print(f"  --> Saved best checkpoint: {out_path}")
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"\nEarly stopping after {args.patience} epochs without improvement.")
                break

    run_t1 = time.perf_counter()
    print(f"\nDone. Best val score: {best_val_score:.4f}")
    print(f"Checkpoint: {os.path.join(args.out_dir, args.ckpt_name)}")
    print(f"Total time: {run_t1 - run_t0:.2f}s")


if __name__ == "__main__":
    main()
