#!/usr/bin/env python3
# ssbert_v3s.py
#
# SS-BERT v3s: v3-dedup with a configurable logit-extraction mode (--logits flag).
#
# Architecture (same as v3-dedup):
#   - Shared multi-head self-attention across all layers (pre-norm)
#   - Two completely separate FFN blocks per layer (donor / acceptor) with separate LayerNorms
#   - Task routing is hard and deterministic: task string passed through forward call
#   - Learned species embedding (Dmel, Athal, Mmus, Hsap, Other) summed into input
#   - Two separate linear classification heads (one per task)
#   - Per-organism deduplication by (seq, label, task) before combining
#
# New: --logits flag controls how the classification representation is extracted:
#   CLS      — logits from the [CLS] token (same as v3-dedup, default)
#   meanpool — mean over all non-PAD token representations
#   sites    — mean of the two tokens spanning the splice-site dinucleotide:
#              donor:    token indices 3 & 4  (k-mers e3GT and GTi1 for k=3)
#              acceptor: token indices S-4 & S-5  (k-mers AGe1 and XAG for k=3),
#                        where S = attn_mask.sum() (real tokens per sequence)
#
# Training:
#   - Pools examples from multiple organisms, each tagged with species label
#   - Randomly masks species ID to Other with 10% probability
#   - Joint donor + acceptor training in a single run
#   - Focal loss: no pos_weight (intentional — pos_weight inside FocalLoss was a v1 bug)
#   - BCE loss: pos_weight = sqrt(neg/pos) per task, computed from training split
#   - Best checkpoint saved by mean(donor_pr_auc, acceptor_pr_auc)
#
# Usage:
#   python ssbert_v3s.py \
#       --pos dmel.pos mmus.pos \
#       --neg dmel.neg mmus.neg \
#       --species Dmel Mmus \
#       --out_dir v3s_model \
#       --k 3 --max_len 32 --epochs 8 --batch_size 256 \
#       --logits sites

import argparse
import contextlib
import math
import os
import random
import re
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
# Species constants
# --------------------------
SPECIES = ["Dmel", "Athal", "Mmus", "Hsap", "Other"]
SPECIES2ID: Dict[str, int] = {s: i for i, s in enumerate(SPECIES)}
OTHER_ID = SPECIES2ID["Other"]
SPECIES_MASK_PROB = 0.10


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
# Parsing input files
# --------------------------
LINE_PAIR_NAMED_RE = re.compile(
    r"^DEBUG\s+donor\s+([A-Za-z]+)\s+acceptor\s+([A-Za-z]+)(?:\s+[+-])?(?:\s+\S.*)?\s*$"
)
LINE_PAIR_RE = re.compile(
    r"^DEBUG\s+pair\s+([A-Za-z]+)\s+([A-Za-z]+)(?:\s+[+-])?(?:\s+\S.*)?\s*$"
)
LINE_SINGLE_RE = re.compile(
    r"^DEBUG\s+(donor|acceptor)\s+([A-Za-z]+)(?:\s+[+-])?\s*$"
)


def read_examples(
    pos_paths: List[str],
    neg_paths: List[str],
    species_id: int,
) -> List[Tuple[str, int, int, str]]:
    """
    Returns list of (sequence, label, species_id, task).
    Each paired line yields two entries (donor + acceptor).
    """
    examples: List[Tuple[str, int, int, str]] = []

    def parse_one_set(paths: List[str], label: int):
        for path in paths:
            with open(path, "r", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line or not line.startswith("DEBUG"):
                        continue

                    m = LINE_PAIR_NAMED_RE.match(line)
                    if m:
                        donor_seq, acc_seq = m.groups()
                        examples.append((donor_seq.upper(), label, species_id, "donor"))
                        examples.append((acc_seq.upper(), label, species_id, "acceptor"))
                        continue

                    m = LINE_PAIR_RE.match(line)
                    if m:
                        donor_seq, acc_seq = m.groups()
                        examples.append((donor_seq.upper(), label, species_id, "donor"))
                        examples.append((acc_seq.upper(), label, species_id, "acceptor"))
                        continue

                    m = LINE_SINGLE_RE.match(line)
                    if m:
                        task, seq = m.groups()
                        examples.append((seq.upper(), label, species_id, task))
                        continue

    parse_one_set(pos_paths, label=1)
    parse_one_set(neg_paths, label=0)
    return examples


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
class BatchV3:
    input_ids: torch.Tensor   # (B, L)
    attn_mask: torch.Tensor   # (B, L)
    species_ids: torch.Tensor # (B,)
    tasks: List[str]          # length B, "donor" or "acceptor"
    labels: torch.Tensor      # (B,)


class SpliceDatasetV3(Dataset):
    def __init__(
        self,
        examples: List[Tuple[str, int, int, str]],
        vocab: Dict[str, int],
        k: int = 3,
        max_len: int = 32,
        mask_species: bool = False,
    ):
        self.examples = examples
        self.vocab = vocab
        self.k = k
        self.max_len = max_len
        self.mask_species = mask_species

        self.pad_id = vocab["[PAD]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        seq, y, species_id, task = self.examples[idx]

        # Clip raw sequence before tokenization (same convention as v1)
        if len(seq) > self.max_len:
            if task == "donor":
                seq = seq[: self.max_len]
            else:
                seq = seq[-self.max_len:]

        kmers = kmerize(seq, self.k)
        ids = [self.cls_id] + encode_kmers(kmers, self.vocab) + [self.sep_id]

        if len(ids) > self.max_len:
            ids = ids[: self.max_len]
            ids[-1] = self.sep_id

        attn_mask = [1] * len(ids)

        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids += [self.pad_id] * pad_len
            attn_mask += [0] * pad_len

        # Species masking: randomly replace with Other during training
        if self.mask_species and random.random() < SPECIES_MASK_PROB:
            species_id = OTHER_ID

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            torch.tensor(species_id, dtype=torch.long),
            task,
            torch.tensor(y, dtype=torch.float32),
        )


def collate_fn(batch) -> BatchV3:
    input_ids, attn_mask, species_ids, tasks, labels = zip(*batch)
    return BatchV3(
        input_ids=torch.stack(input_ids, dim=0),
        attn_mask=torch.stack(attn_mask, dim=0),
        species_ids=torch.stack(species_ids, dim=0),
        tasks=list(tasks),
        labels=torch.stack(labels, dim=0),
    )


# --------------------------
# Model
# --------------------------
class SharedAttentionBranchedFFNLayer(nn.Module):
    """
    Transformer layer with shared pre-norm MHA and task-specific FFN branches.

    Structure per layer:
      x → shared LN → shared MHA → + residual → task LN → task FFN → + residual
    """

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        # Shared attention
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)

        # Donor FFN branch (with separate LN)
        self.ln_donor = nn.LayerNorm(d_model)
        self.ffn_donor = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

        # Acceptor FFN branch (with separate LN)
        self.ln_acceptor = nn.LayerNorm(d_model)
        self.ffn_acceptor = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        task: str,
    ) -> torch.Tensor:
        # Shared pre-norm attention + residual
        residual = x
        x_norm = self.attn_ln(x)
        attn_out, _ = self.attn(
            x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = residual + self.attn_drop(attn_out)

        # Task-specific pre-norm FFN + residual
        residual = x
        if task == "donor":
            x = residual + self.ffn_donor(self.ln_donor(x))
        else:
            x = residual + self.ffn_acceptor(self.ln_acceptor(x))

        return x


class SharedBackboneV3(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        n_species: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.species_emb = nn.Embedding(n_species, d_model)
        self.dropout = nn.Dropout(dropout)

        ff_dim = d_model * ff_mult
        self.layers = nn.ModuleList([
            SharedAttentionBranchedFFNLayer(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])

        self.head_donor = nn.Linear(d_model, 1)
        self.head_acceptor = nn.Linear(d_model, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        species_ids: torch.Tensor,
        task: str,
        logits_mode: str = "CLS",
    ) -> torch.Tensor:
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)

        x = self.tok_emb(input_ids) + self.pos_emb(pos) + self.species_emb(species_ids).unsqueeze(1)
        x = self.dropout(x)

        key_padding_mask = (attn_mask == 0)  # True where PAD
        for layer in self.layers:
            x = layer(x, key_padding_mask, task)

        # --- Representation extraction ---
        if logits_mode == "CLS":
            rep = x[:, 0, :]  # (B, D)

        elif logits_mode == "meanpool":
            # Average over all non-PAD positions (includes [CLS] and [SEP])
            mask_f = attn_mask.float().unsqueeze(-1)  # (B, L, 1)
            rep = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)  # (B, D)

        elif logits_mode == "sites":
            D = x.size(2)
            if task == "donor":
                # For k=3 with 3 exonic bp before GT:
                #   token 3 = kmer "e3GT",  token 4 = kmer "GTi1"
                # Donor sequences are clipped from the right, so these indices are fixed.
                t3 = x[:, 3, :]  # (B, D)
                t4 = x[:, 4, :]  # (B, D)
                rep = (t3 + t4) / 2.0  # (B, D)
            else:
                # For k=3 with 3 exonic bp after AG:
                #   S = total real tokens per sequence (attn_mask.sum)
                #   token S-4 = kmer "AGe1",  token S-5 = kmer "XAG"
                # Acceptor sequences are clipped from the left, so the 3 exonic bp are
                # always at the end and these offsets from S are fixed.
                S = attn_mask.sum(dim=1)  # (B,) — counts [CLS] + kmers + [SEP]
                idx_ag1 = (S - 4).clamp(min=0)  # kmer "AGe1"
                idx_xag = (S - 5).clamp(min=0)  # kmer "XAG"
                idx_ag1_exp = idx_ag1.view(-1, 1, 1).expand(-1, 1, D)
                idx_xag_exp = idx_xag.view(-1, 1, 1).expand(-1, 1, D)
                tok_ag1 = x.gather(1, idx_ag1_exp).squeeze(1)  # (B, D)
                tok_xag = x.gather(1, idx_xag_exp).squeeze(1)  # (B, D)
                rep = (tok_ag1 + tok_xag) / 2.0  # (B, D)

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
    """Binary focal loss from logits. No pos_weight — intentional.

    gamma may be a scalar float or a per-example (B,) tensor for per-species weighting.
    """
    def __init__(self, gamma: float = 3.0):
        super().__init__()
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        gamma: torch.Tensor = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        g = gamma if gamma is not None else self.gamma
        focal_weight = (1 - pt) ** g
        return (focal_weight * bce).mean()


# --------------------------
# Evaluation
# --------------------------
@torch.no_grad()
def evaluate_task(model, loader, device, task: str, logits_mode: str, use_amp: bool = False):
    """Evaluate one task (donor or acceptor) on a loader that has mixed tasks."""
    model.eval()
    all_logits = []
    all_labels = []

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()

    for batch in loader:
        # Filter to this task
        idxs = [i for i, t in enumerate(batch.tasks) if t == task]
        if not idxs:
            continue

        input_ids = batch.input_ids[idxs].to(device)
        attn_mask = batch.attn_mask[idxs].to(device)
        species_ids = batch.species_ids[idxs].to(device)
        labels = batch.labels[idxs]

        with amp_ctx:
            logits = model(input_ids, attn_mask, species_ids, task=task, logits_mode=logits_mode)
        all_logits.append(logits.detach().cpu().float().numpy())
        all_labels.append(labels.numpy())

    if not all_logits:
        return {}

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs = sigmoid_np(logits)

    out = {}
    out["acc@0.5"] = float(np.mean((probs >= 0.5) == (labels >= 0.5)))
    out["n"] = int(labels.size)
    out["pos"] = int(labels.sum())
    out["neg"] = int(labels.size - labels.sum())

    if len(np.unique(labels)) > 1:
        if roc_auc_score is not None:
            out["roc_auc"] = float(roc_auc_score(labels, probs))
        if average_precision_score is not None:
            out["pr_auc"] = float(average_precision_score(labels, probs))

    return out


# --------------------------
# Data splitting
# --------------------------
def stratified_split(
    examples: List[Tuple[str, int, int, str]],
    val_frac: float = 0.1,
    seed: int = 1337,
):
    """Stratify by (label, task) to ensure balanced representation in both splits."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[int, str], list] = {}
    for ex in examples:
        key = (int(ex[1]), ex[3])  # (label, task)
        buckets.setdefault(key, []).append(ex)

    train, val = [], []
    for items in buckets.values():
        rng.shuffle(items)
        n_val = max(1, int(len(items) * val_frac)) if len(items) > 0 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# --------------------------
# Main
# --------------------------
def dedup_examples(
    examples: List[Tuple[str, int, int, str]],
    label: str = "",
) -> Tuple[List[Tuple[str, int, int, str]], int]:
    """
    Deduplicate by (seq, label, task). Species ID is preserved from first occurrence.
    Returns (deduped_list, n_removed).
    """
    seen = set()
    out = []
    for ex in examples:
        key = (ex[0], ex[1], ex[3])  # (seq, label, task)
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out, len(examples) - len(out)


def main():
    setproctitle("ssbert_v3s - cadwani")
    ap = argparse.ArgumentParser(
        description="SS-BERT v3s: v3-dedup with configurable logit-extraction mode (--logits)"
    )

    # Data
    ap.add_argument("--pos", nargs="+", required=True,
                    help="Positive file(s) (.pwm.err). One per organism, same order as --species.")
    ap.add_argument("--neg", nargs="+", required=True,
                    help="Negative file(s) (.neg.pwm.err). One per organism, same order as --species.")
    ap.add_argument("--species", nargs="+", required=True,
                    help=f"Species label per pos/neg file pair. Choices: {SPECIES}. "
                         "Use 'Other' for unlisted organisms.")

    # Output
    ap.add_argument("--out_dir", type=str, default=None,
                    help="Output directory (default: v3s_model)")

    # Tokenization
    ap.add_argument("--k", type=int, default=3)

    # Model hyperparameters
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--ff_mult", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)

    # Training hyperparameters
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    # Validation split
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)

    # DataLoader
    ap.add_argument("--num_workers", type=int, default=2)

    # Loss
    ap.add_argument("--pos_weight", type=float, default=None,
                    help="Manual pos_weight for BCE (applied to both tasks). "
                         "If not set, computed as sqrt(neg/pos) per task from training split.")
    ap.add_argument("--loss", choices=["bce", "focal"], default="focal")
    ap.add_argument("--focal_gamma", type=float, default=3.0)
    ap.add_argument("--species_gammas", nargs="+", type=float, default=None, metavar="GAMMA",
                    help="Per-species focal gamma values, one per --species entry (same order). "
                         "Falls back to --focal_gamma for any species not covered and for Other. "
                         "Only used when --loss=focal. Example: --species_gammas 2.5 1.5 1.0 2.0")

    # LR scheduler
    ap.add_argument("--scheduler", choices=["none", "cosine_warm"], default="none")
    ap.add_argument("--warmup_frac", type=float, default=0.05)

    # Early stopping
    ap.add_argument("--patience", type=int, default=5)

    # Mixed precision
    ap.add_argument("--amp", action="store_true",
                    help="Enable AMP with bfloat16 (requires CUDA; A100/H100 recommended).")

    # Checkpoint
    ap.add_argument("--ckpt_name", type=str, default="best.pt")

    # Logit extraction mode (new in v3s)
    ap.add_argument("--logits", choices=["CLS", "meanpool", "sites"], default="CLS",
                    help="How to extract the representation for classification. "
                         "CLS: [CLS] token (default, same as v3-dedup). "
                         "meanpool: mean over all non-PAD tokens. "
                         "sites: mean of the two k-mer tokens spanning the splice-site "
                         "dinucleotide (GT for donor, AG for acceptor).")

    args = ap.parse_args()

    # Validate species list
    if len(args.pos) != len(args.neg):
        ap.error("--pos and --neg must have the same number of files.")
    if len(args.species) != len(args.pos):
        ap.error("--species must have one label per pos/neg file pair.")
    for s in args.species:
        if s not in SPECIES2ID:
            ap.error(f"Unknown species '{s}'. Valid choices: {SPECIES}")

    run_t0 = time.perf_counter()
    set_seed(args.seed)

    out_dir = args.out_dir or "v3s_model"
    os.makedirs(out_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")
    print(f"Logits mode: {args.logits}")
    pin = (device == "cuda")

    use_amp = args.amp and device == "cuda"
    if use_amp:
        print("AMP enabled: bfloat16 autocast")
    elif args.amp:
        print("WARNING: --amp requested but no CUDA device found; AMP disabled.")

    if device == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 for any fp32 matmuls

    # Load all data (with per-organism deduplication)
    all_examples: List[Tuple[str, int, int, str]] = []
    for pos_path, neg_path, sp_label in zip(args.pos, args.neg, args.species):
        sp_id = SPECIES2ID[sp_label]
        exs = read_examples([pos_path], [neg_path], sp_id)
        exs, n_removed = dedup_examples(exs)
        print(f"  {sp_label}: {len(exs)} examples after dedup "
              f"(removed {n_removed}) from {os.path.basename(pos_path)}/{os.path.basename(neg_path)}")
        all_examples.extend(exs)

    if len(all_examples) == 0:
        raise RuntimeError("No examples parsed. Check file formats / regex in script.")

    n_pos = sum(y for _, y, _, _ in all_examples)
    n_neg = len(all_examples) - n_pos
    print(f"\nTotal examples: {len(all_examples)} | pos={n_pos} | neg={n_neg}")

    train_ex, val_ex = stratified_split(all_examples, val_frac=args.val_frac, seed=args.seed)

    # Per-task counts from training split (for pos_weight)
    task_counts: Dict[str, Dict[str, int]] = {"donor": {"pos": 0, "neg": 0}, "acceptor": {"pos": 0, "neg": 0}}
    for _, y, _, task in train_ex:
        task_counts[task]["pos" if y == 1 else "neg"] += 1

    print(f"Train: {len(train_ex)} | Val: {len(val_ex)}")
    for task in ("donor", "acceptor"):
        tc = task_counts[task]
        print(f"  {task}: train pos={tc['pos']} neg={tc['neg']}")

    # Vocab
    vocab = build_kmer_vocab(args.k)
    print(f"Vocab size (k={args.k}): {len(vocab)}")

    # Datasets
    train_ds = SpliceDatasetV3(train_ex, vocab=vocab, k=args.k, max_len=args.max_len, mask_species=True)
    val_ds = SpliceDatasetV3(val_ex, vocab=vocab, k=args.k, max_len=args.max_len, mask_species=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin, collate_fn=collate_fn, drop_last=False,
    )

    # Model
    model = SharedBackboneV3(
        vocab_size=len(vocab),
        max_len=args.max_len,
        n_species=len(SPECIES),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ff_mult=args.ff_mult,
        dropout=args.dropout,
    ).to(device)

    # torch.compile (PyTorch 2.0+)
    # fullgraph=False: allows graph breaks for the dynamic task-string branching
    # dynamic=True: avoids recompilation when donor/acceptor sub-batch sizes vary
    if hasattr(torch, "compile"):
        model = torch.compile(model, fullgraph=False, dynamic=True)
        print("torch.compile enabled (fullgraph=False, dynamic=True)")
    else:
        print("torch.compile not available (requires PyTorch >= 2.0); skipping.")

    # Build per-species gamma map (focal only)
    gamma_map: Dict[int, float] = {sid: args.focal_gamma for sid in SPECIES2ID.values()}
    if args.species_gammas is not None:
        if len(args.species_gammas) != len(args.species):
            ap.error("--species_gammas must have the same number of values as --species.")
        for sp_label, g in zip(args.species, args.species_gammas):
            gamma_map[SPECIES2ID[sp_label]] = g
        gamma_str = ", ".join(f"{s}={gamma_map[SPECIES2ID[s]]}" for s in args.species)
        print(f"Per-species focal gamma: {gamma_str} | Other={args.focal_gamma}")

    # Loss criteria (one per task for BCE, shared for focal)
    if args.loss == "focal":
        criterion_donor = FocalLoss(gamma=args.focal_gamma)
        criterion_acceptor = FocalLoss(gamma=args.focal_gamma)
        print(f"Using FocalLoss(default gamma={args.focal_gamma}) — no pos_weight")
    else:
        def make_pw(task):
            if args.pos_weight is not None:
                pw = float(args.pos_weight)
            else:
                tc = task_counts[task]
                pw = np.sqrt(tc["neg"] / max(1, tc["pos"])) if tc["pos"] > 0 else 1.0
            return torch.tensor([pw], dtype=torch.float32, device=device)

        pw_d = make_pw("donor")
        pw_a = make_pw("acceptor")
        criterion_donor = nn.BCEWithLogitsLoss(pos_weight=pw_d)
        criterion_acceptor = nn.BCEWithLogitsLoss(pos_weight=pw_a)
        print(f"Using BCEWithLogitsLoss | donor pos_weight={pw_d.item():.4f} | acceptor pos_weight={pw_a.item():.4f}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        fused=(device == "cuda"),
    )

    # LR schedule
    total_steps = args.epochs * max(1, len(train_loader))
    if args.scheduler == "cosine_warm":
        warmup_steps = max(1, int(total_steps * args.warmup_frac))
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.05 + 0.5 * (1.0 - 0.05) * (1 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(f"Using cosine_warm scheduler: {warmup_steps} warmup steps, {total_steps} total steps")
    else:
        scheduler = None
        def lr_at(step):
            min_lr = args.lr * 0.1
            return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * step / total_steps))

    # Initial validation
    init_d = evaluate_task(model, val_loader, device, "donor", args.logits, use_amp=use_amp)
    init_a = evaluate_task(model, val_loader, device, "acceptor", args.logits, use_amp=use_amp)
    print(f"\nVal before training — donor: {init_d}")
    print(f"Val before training — acceptor: {init_a}")

    best_val_score = -1e9
    epochs_no_improve = 0
    global_step = 0

    print(f"Starting training with lr={args.lr:.2e}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False, unit="batch")
        for batch in pbar:
            # Split batch by task
            donor_idxs = [i for i, t in enumerate(batch.tasks) if t == "donor"]
            acc_idxs = [i for i, t in enumerate(batch.tasks) if t == "acceptor"]

            loss = torch.tensor(0.0, device=device)

            with amp_ctx:
                for task, idxs, criterion in [
                    ("donor", donor_idxs, criterion_donor),
                    ("acceptor", acc_idxs, criterion_acceptor),
                ]:
                    if not idxs:
                        continue
                    input_ids = batch.input_ids[idxs].to(device)
                    attn_mask = batch.attn_mask[idxs].to(device)
                    species_ids = batch.species_ids[idxs].to(device)
                    labels = batch.labels[idxs].to(device)

                    logits = model(input_ids, attn_mask, species_ids, task=task, logits_mode=args.logits)
                    if args.loss == "focal" and args.species_gammas is not None:
                        gamma_t = torch.tensor(
                            [gamma_map[sid.item()] for sid in species_ids],
                            dtype=torch.float32, device=device,
                        )
                        loss = loss + criterion(logits, labels, gamma=gamma_t)
                    else:
                        loss = loss + criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            if scheduler is not None:
                scheduler.step()
            else:
                lr = lr_at(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

            running_loss += loss.item()
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)
        d_metrics = evaluate_task(model, val_loader, device, "donor", args.logits, use_amp=use_amp)
        a_metrics = evaluate_task(model, val_loader, device, "acceptor", args.logits, use_amp=use_amp)

        d_pr = d_metrics.get("pr_auc", d_metrics.get("roc_auc", d_metrics.get("acc@0.5", 0.0)))
        a_pr = a_metrics.get("pr_auc", a_metrics.get("roc_auc", a_metrics.get("acc@0.5", 0.0)))
        score = (d_pr + a_pr) / 2.0

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val donor:    {d_metrics}")
        print(f"  Val acceptor: {a_metrics}")
        print(f"  Mean val score: {score:.4f}")

        if score > best_val_score:
            best_val_score = score
            epochs_no_improve = 0
            ckpt = {
                "args": vars(args),
                "vocab": vocab,
                "species2id": SPECIES2ID,
                "model_state": model.state_dict(),
            }
            out_path = os.path.join(out_dir, args.ckpt_name)
            torch.save(ckpt, out_path)
            print(f" ----- Saved best checkpoint to: {out_path} ------")
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(f"\nEarly stopping: no improvement for {args.patience} epochs.")
                break

    run_t1 = time.perf_counter()
    print(f"\nDone. Best mean val score: {best_val_score:.4f}")
    print(f"Checkpoint: {os.path.join(out_dir, args.ckpt_name)}")
    print(f"Total run time: {run_t1 - run_t0:.2f} seconds")


if __name__ == "__main__":
    main()
