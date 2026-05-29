#!/usr/bin/env python3
# score_splice_sites_tsv_v3s.py
#
# Score splice sites using a SS-BERT v3s checkpoint.
# Reads the --logits mode (CLS / meanpool / sites) from the saved checkpoint args
# and applies the same extraction logic used during training.
#
# Includes the same --dedup_seqs and --train_seqs features as
# score_splice_sites_tsv_v3-dedup.py.
#
# Input TSV format:
#   transcript_id  gene_id  site_type  intron_index  chrom  strand  boundary_pos  seq  [species]
#
# Output TSV format (compatible with evaluate_v2/evaluate_scores_old.sh):
#   transcript_id  min_intron_index  Score_donor  Score_acceptor  min_donor_times_acceptor
#
# Usage:
#   python score_splice_sites_tsv_v3s.py \
#       --in_tsv test_sites.tsv \
#       --ckpt v3s_model/best.pt \
#       --out_tsv test_sites_scored.tsv \
#       --species Dmel \
#       --dedup_seqs

import argparse
import csv
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def resolve_checkpoint(ckpt: Optional[str], hf_repo: Optional[str],
                       hf_filename: str, hf_revision: str) -> str:
    """Return a local path to the checkpoint, downloading from HuggingFace if --hf_repo set."""
    if ckpt and os.path.exists(ckpt):
        return ckpt
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise RuntimeError(
                "huggingface_hub is required for --hf_repo. "
                "Install with: pip install huggingface_hub"
            ) from e
        print(f"Downloading {hf_filename} from HuggingFace {hf_repo} (rev={hf_revision})...")
        return hf_hub_download(repo_id=hf_repo, filename=hf_filename, revision=hf_revision)
    if ckpt:
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    raise ValueError("Must provide either --ckpt or --hf_repo")


# --------------------------
# Species constants (must match ssbert_v3s.py)
# --------------------------
SPECIES = ["Dmel", "Athal", "Mmus", "Hsap", "Other"]
SPECIES2ID: Dict[str, int] = {s: i for i, s in enumerate(SPECIES)}
OTHER_ID = SPECIES2ID["Other"]


# --------------------------
# Device selection
# --------------------------
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------
# Tokenizer (must match training)
# --------------------------
SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"]


def kmerize(seq: str, k: int) -> List[str]:
    if len(seq) < k:
        return []
    return [seq[i: i + k] for i in range(0, len(seq) - k + 1)]


def encode_kmers(kmers: List[str], vocab: Dict[str, int]) -> List[int]:
    unk = vocab.get("[UNK]", 3)
    return [vocab.get(km, unk) for km in kmers]


# --------------------------
# Dataset for scoring
# --------------------------
@dataclass
class ScoreBatch:
    input_ids: torch.Tensor
    attn_mask: torch.Tensor
    species_ids: torch.Tensor


class SeqDatasetV3(Dataset):
    def __init__(
        self,
        seqs: List[str],
        species_ids: List[int],
        vocab: Dict[str, int],
        k: int,
        max_len: int,
        task: str,
    ):
        self.seqs = seqs
        self.species_ids = species_ids
        self.vocab = vocab
        self.k = k
        self.max_len = max_len
        self.task = task

        self.pad_id = vocab["[PAD]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx].strip().upper()

        # Clip (same as training)
        if len(seq) > self.max_len:
            if self.task == "donor":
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

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            torch.tensor(self.species_ids[idx], dtype=torch.long),
        )


def collate_fn(batch) -> ScoreBatch:
    input_ids, attn_mask, species_ids = zip(*batch)
    return ScoreBatch(
        input_ids=torch.stack(input_ids, dim=0),
        attn_mask=torch.stack(attn_mask, dim=0),
        species_ids=torch.stack(species_ids, dim=0),
    )


# --------------------------
# Model (must match ssbert_v3s.py)
# --------------------------
class SharedAttentionBranchedFFNLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.ln_donor = nn.LayerNorm(d_model)
        self.ffn_donor = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

        self.ln_acceptor = nn.LayerNorm(d_model)
        self.ffn_acceptor = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask, task):
        residual = x
        x_norm = self.attn_ln(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, key_padding_mask=key_padding_mask, need_weights=False)
        x = residual + self.attn_drop(attn_out)

        residual = x
        if task == "donor":
            x = residual + self.ffn_donor(self.ln_donor(x))
        else:
            x = residual + self.ffn_acceptor(self.ln_acceptor(x))
        return x


class SharedBackboneV3(nn.Module):
    def __init__(self, vocab_size, max_len, n_species, d_model, n_heads, n_layers, ff_mult, dropout):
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

    def forward(self, input_ids, attn_mask, species_ids, task, logits_mode="CLS"):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        x = self.tok_emb(input_ids) + self.pos_emb(pos) + self.species_emb(species_ids).unsqueeze(1)
        x = self.dropout(x)
        key_padding_mask = (attn_mask == 0)
        for layer in self.layers:
            x = layer(x, key_padding_mask, task)

        if logits_mode == "CLS":
            rep = x[:, 0, :]

        elif logits_mode == "meanpool":
            mask_f = attn_mask.float().unsqueeze(-1)
            rep = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        elif logits_mode == "sites":
            D = x.size(2)
            if task == "donor":
                rep = (x[:, 3, :] + x[:, 4, :]) / 2.0
            else:
                S = attn_mask.sum(dim=1)
                idx_ag1 = (S - 4).clamp(min=0)
                idx_xag = (S - 5).clamp(min=0)
                idx_ag1_exp = idx_ag1.view(-1, 1, 1).expand(-1, 1, D)
                idx_xag_exp = idx_xag.view(-1, 1, 1).expand(-1, 1, D)
                tok_ag1 = x.gather(1, idx_ag1_exp).squeeze(1)
                tok_xag = x.gather(1, idx_xag_exp).squeeze(1)
                rep = (tok_ag1 + tok_xag) / 2.0

        else:
            raise ValueError(f"Unknown logits_mode: {logits_mode!r}")

        if task == "donor":
            return self.head_donor(rep).squeeze(-1)
        else:
            return self.head_acceptor(rep).squeeze(-1)


# --------------------------
# Checkpoint loading
# --------------------------
def load_checkpoint(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    saved_args = ckpt["args"]
    vocab = ckpt["vocab"]
    species2id = ckpt.get("species2id", SPECIES2ID)

    n_species = len(species2id)
    ff_mult = int(saved_args.get("ff_mult", 4))
    logits_mode = saved_args.get("logits", "CLS")

    model = SharedBackboneV3(
        vocab_size=len(vocab),
        max_len=int(saved_args["max_len"]),
        n_species=n_species,
        d_model=int(saved_args["d_model"]),
        n_heads=int(saved_args["n_heads"]),
        n_layers=int(saved_args["n_layers"]),
        ff_mult=ff_mult,
        dropout=float(saved_args["dropout"]),
    )
    state = ckpt["model_state"]
    # Checkpoints saved from torch.compile()-wrapped models have an "_orig_mod." prefix; strip it.
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    k = int(saved_args["k"])
    max_len = int(saved_args["max_len"])
    return model, vocab, species2id, k, max_len, logits_mode


# --------------------------
# Training sequence loader (for train/test overlap removal)
# --------------------------
_PAIR_NAMED_RE = re.compile(
    r"^DEBUG\s+donor\s+([A-Za-z]+)\s+acceptor\s+([A-Za-z]+)(?:\s+[+-])?(?:\s+\S.*)?\s*$"
)
_PAIR_RE = re.compile(
    r"^DEBUG\s+pair\s+([A-Za-z]+)\s+([A-Za-z]+)(?:\s+[+-])?(?:\s+\S.*)?\s*$"
)


def load_train_seqs(paths: List[str]) -> Set[str]:
    """Extract all sequences from .pwm.err training files into a set."""
    seqs: Set[str] = set()
    for path in paths:
        with open(path, "r", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("DEBUG"):
                    continue
                m = _PAIR_NAMED_RE.match(line)
                if m:
                    seqs.add(m.group(1).upper())
                    seqs.add(m.group(2).upper())
                    continue
                m = _PAIR_RE.match(line)
                if m:
                    seqs.add(m.group(1).upper())
                    seqs.add(m.group(2).upper())
    return seqs


# --------------------------
# Scoring
# --------------------------
@torch.no_grad()
def predict_probs(
    model: nn.Module,
    vocab: Dict[str, int],
    k: int,
    max_len: int,
    seqs: List[str],
    species_ids: List[int],
    task: str,
    logits_mode: str,
    device: str,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    ds = SeqDatasetV3(seqs, species_ids, vocab=vocab, k=k, max_len=max_len, task=task)
    pin = (device == "cuda")
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin, collate_fn=collate_fn, drop_last=False,
    )
    probs = []
    for batch in tqdm(dl, desc="Scoring", unit="batch", leave=True):
        input_ids = batch.input_ids.to(device)
        attn_mask = batch.attn_mask.to(device)
        species_ids_t = batch.species_ids.to(device)
        logits = model(input_ids, attn_mask, species_ids_t, task=task, logits_mode=logits_mode)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        probs.append(p)
    if probs:
        return np.concatenate(probs).astype(np.float32)
    return np.array([], dtype=np.float32)


# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Score splice sites with SS-BERT v3s, output per-transcript min-intron scores. "
                    "The logits extraction mode (CLS/meanpool/sites) is read from the checkpoint."
    )
    ap.add_argument("--in_tsv", required=True,
                    help="Input TSV (per-site rows with site_type column)")
    ap.add_argument("--ckpt", default=None,
                    help="Path to local v3s checkpoint (best.pt). "
                         "Optional if --hf_repo is provided.")
    ap.add_argument("--hf_repo", default=None,
                    help="HuggingFace repo ID (e.g. 'username/v3s-sites-100bp'). "
                         "Downloads --hf_filename from that repo. "
                         "Ignored if --ckpt exists locally.")
    ap.add_argument("--hf_filename", default="best.pt",
                    help="Filename within the HF repo to download. Default: best.pt")
    ap.add_argument("--hf_revision", default="main",
                    help="Git revision (branch / tag / commit) on the HF repo. Default: main")
    ap.add_argument("--out_tsv", required=True,
                    help="Output TSV (5-column format for evaluate_scores_old.sh)")
    ap.add_argument("--species", type=str, default="Other",
                    help=f"Default species label if not in TSV. Choices: {SPECIES}. Default: Other")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--dedup_seqs", action="store_true",
                    help="Score only unique (seq, species_id) pairs per task and map scores back "
                         "to all rows. Reduces GPU work with identical results.")
    ap.add_argument("--train_seqs", nargs="+", default=None, metavar="PWMERR_FILE",
                    help="One or more .pwm.err training files. Any transcript whose donor or "
                         "acceptor sequence for any intron appears in these files is excluded "
                         "from the output (transcript-level exclusion).")
    args = ap.parse_args()

    if args.species not in SPECIES2ID:
        ap.error(f"Unknown species '{args.species}'. Valid: {SPECIES}")

    device = pick_device() if args.device == "auto" else args.device
    print(f"Scoring device: {device}")

    ckpt_path = resolve_checkpoint(args.ckpt, args.hf_repo, args.hf_filename, args.hf_revision)
    print(f"Loading checkpoint: {ckpt_path}")
    model, vocab, species2id, k, max_len, logits_mode = load_checkpoint(ckpt_path, device)
    print(f"Loaded checkpoint: k={k}, max_len={max_len}, logits_mode={logits_mode}")

    # Load training sequences for overlap removal
    train_seq_set: Set[str] = set()
    if args.train_seqs:
        train_seq_set = load_train_seqs(args.train_seqs)
        print(f"Loaded {len(train_seq_set):,} unique training sequences from {len(args.train_seqs)} file(s).")

    default_species_id = species2id.get(args.species, OTHER_ID)

    # Read input TSV
    donor_rows: List[int] = []
    acceptor_rows: List[int] = []
    all_rows: List[dict] = []

    required = {"transcript_id", "gene_id", "site_type", "intron_index", "chrom", "strand", "boundary_pos", "seq"}

    with open(args.in_tsv, "r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise RuntimeError(f"Input TSV missing required columns: {sorted(missing)}")
        has_species_col = "species" in fields

        for i, row in enumerate(reader):
            all_rows.append(row)
            site_type = row["site_type"].strip().lower()
            if site_type == "donor":
                donor_rows.append(i)
            elif site_type == "acceptor":
                acceptor_rows.append(i)
            else:
                raise RuntimeError(f"Unknown site_type '{row['site_type']}' on line {i + 2}")

    def get_species_id(row: dict) -> int:
        if has_species_col:
            sp = row.get("species", args.species).strip()
            return species2id.get(sp, OTHER_ID)
        return default_species_id

    # Score donor and acceptor sites
    probs_out = [None] * len(all_rows)

    def score_task(row_indices: List[int], task: str):
        if not row_indices:
            return
        if args.dedup_seqs:
            key_to_uid: Dict[Tuple[str, int], int] = {}
            unique_seqs: List[str] = []
            unique_sp_ids: List[int] = []
            row_uid: List[int] = []
            for ri in row_indices:
                seq = all_rows[ri]["seq"].strip().upper()
                sp_id = get_species_id(all_rows[ri])
                key = (seq, sp_id)
                if key not in key_to_uid:
                    key_to_uid[key] = len(unique_seqs)
                    unique_seqs.append(seq)
                    unique_sp_ids.append(sp_id)
                row_uid.append(key_to_uid[key])
            probs = predict_probs(model, vocab, k, max_len, unique_seqs, unique_sp_ids,
                                  task, logits_mode, device, args.batch_size, args.num_workers)
            for ri, uid in zip(row_indices, row_uid):
                probs_out[ri] = float(probs[uid])
            print(f"Scored {len(row_indices)} {task} sites "
                  f"({len(unique_seqs)} unique after dedup).")
        else:
            seqs = [all_rows[i]["seq"].strip().upper() for i in row_indices]
            sp_ids = [get_species_id(all_rows[i]) for i in row_indices]
            probs = predict_probs(model, vocab, k, max_len, seqs, sp_ids,
                                  task, logits_mode, device, args.batch_size, args.num_workers)
            for ri, p in zip(row_indices, probs):
                probs_out[ri] = float(p)
            print(f"Scored {len(row_indices)} {task} sites.")

    score_task(donor_rows, "donor")
    score_task(acceptor_rows, "acceptor")

    # Group by (transcript_id, intron_index) to get per-intron donor+acceptor scores
    intron_donor: Dict[Tuple[str, str], float] = {}
    intron_acceptor: Dict[Tuple[str, str], float] = {}

    for i, row in enumerate(all_rows):
        key = (row["transcript_id"], row["intron_index"])
        site_type = row["site_type"].strip().lower()
        p = probs_out[i]
        if p is None:
            continue
        if site_type == "donor":
            intron_donor[key] = p
        else:
            intron_acceptor[key] = p

    # Compute per-intron product score, then find per-transcript minimum
    transcript_introns: Dict[str, List[Tuple[str, float, float, float]]] = defaultdict(list)

    all_intron_keys = set(intron_donor.keys()) | set(intron_acceptor.keys())
    for key in all_intron_keys:
        transcript_id, intron_index = key
        sd = intron_donor.get(key)
        sa = intron_acceptor.get(key)
        if sd is None or sa is None:
            continue
        product = sd * sa
        transcript_introns[transcript_id].append((intron_index, sd, sa, product))

    # Exclude transcripts with any train/test overlap (transcript-level)
    if train_seq_set:
        seq_by_key: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for row in all_rows:
            key = (row["transcript_id"], row["intron_index"])
            seq = row["seq"].strip().upper()
            site = row["site_type"].strip().lower()
            d, a = seq_by_key.get(key, ("", ""))
            seq_by_key[key] = (seq if site == "donor" else d, seq if site == "acceptor" else a)

        before = len(transcript_introns)
        overlapping: Set[str] = set()
        for tid, introns in transcript_introns.items():
            for intron_index, _, _, _ in introns:
                d_seq, a_seq = seq_by_key.get((tid, intron_index), ("", ""))
                if d_seq in train_seq_set or a_seq in train_seq_set:
                    overlapping.add(tid)
                    break
        for tid in overlapping:
            del transcript_introns[tid]
        print(f"Excluded {len(overlapping):,} transcripts with train/test overlap "
              f"({before} -> {len(transcript_introns)} remaining).")

    # Write output: one row per transcript (the intron with minimum product score)
    out_fields = ["transcript_id", "min_intron_index", "Score_donor", "Score_acceptor", "min_donor_times_acceptor"]

    n_written = 0
    with open(args.out_tsv, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(out_fields)
        for transcript_id in sorted(transcript_introns.keys()):
            introns = transcript_introns[transcript_id]
            min_intron = min(introns, key=lambda x: x[3])
            intron_index, sd, sa, product = min_intron
            w.writerow([
                transcript_id,
                intron_index,
                f"{sd:.6f}",
                f"{sa:.6f}",
                str(product),
            ])
            n_written += 1

    print(f"Done. Wrote {n_written} transcript scores to: {args.out_tsv}")


if __name__ == "__main__":
    main()
