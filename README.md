# SS-BERT v3s

A transformer-based splice-site predictor for eukaryotic genomes. SS-BERT v3s
scores each candidate donor (GT) and acceptor (AG) dinucleotide using a shared
self-attention backbone with task-specific feed-forward branches (donor vs.
acceptor) and a configurable logit-extraction mode.

Two model variants are provided:

- **`v3s`** — multi-species model with a learned species embedding (Dmel,
  Athal, Mmus, Hsap, Other). Trained jointly on multiple organisms; the
  species ID is randomly masked to `Other` during training so the model also
  learns species-agnostic features.
- **`v3s_nospf`** — no-species variant. Identical architecture minus the
  species embedding. Useful when you only care about one organism or want to
  avoid the species-conditioning bias.

Both share the same 3-step pipeline: extract splice-site windows from a
GTF/GFF3 → train → score new transcripts.

## Quick start

```bash
pip install -r requirements.txt
```

You have two paths:

### Path A — Use a pretrained checkpoint

Skip training; point either scorer at a HuggingFace repo with `--hf_repo` and
it will download and cache the checkpoint on first use:

```bash
# v3s (species-aware) — best mode (sites pooling)
python3 scripts/score_splice_sites_tsv_v3s.py \
    --in_tsv  test_sites.tsv \
    --hf_repo cadwani/v3s-sites-100bp \
    --out_tsv scores.tsv \
    --species Hsap

# v3s_nospf (no species) — 400 bp centered windows
python3 scripts/score_splice_sites_tsv_v3s_nospf.py \
    --in_tsv  test_sites.tsv \
    --hf_repo cadwani/v3s-nospf-sites-400bp \
    --out_tsv scores.tsv
```

#### All pretrained checkpoints

| HuggingFace repo | Variant | Pooling | Window | Notes |
|---|---|---|---|---|
| `cadwani/v3s-sites-100bp` | species-aware | `sites` | 100 bp | Strongest v3s pooling; recommended default for the species-aware scorer |
| `cadwani/v3s-cls-100bp` | species-aware | `CLS` | 100 bp | Ablation / comparison |
| `cadwani/v3s-meanpool-100bp` | species-aware | `meanpool` | 100 bp | Ablation / comparison |
| `cadwani/v3s-nospf-sites-100bp` | no species | `sites` | 100 bp | Hsap-trained; 100 bp asymmetric window |
| `cadwani/v3s-nospf-sites-400bp` | no species | `sites` | 400 bp | Hsap-trained; 400 bp centered window — recommended default for the nospf scorer |

The logit-extraction mode is saved in each checkpoint, so the scorer applies
the right pooling automatically — no flag needed.

Both scorers accept either `--ckpt <local_path>` (existing behavior) or
`--hf_repo <user>/<repo>` (new). If you only pass `--hf_repo`, the file
`best.pt` is downloaded from the repo's `main` branch. Override with
`--hf_filename` / `--hf_revision` if needed. Downloads are cached in the
standard HuggingFace cache (`~/.cache/huggingface/hub/`), so re-runs don't
re-fetch.

If you'd rather download manually first (e.g. to inspect the file):

```bash
huggingface-cli download cadwani/v3s-sites-100bp best.pt --local-dir checkpoints/v3s
python3 scripts/score_splice_sites_tsv_v3s.py --ckpt checkpoints/v3s/best.pt ...
```

### Path B — Train your own

Each variant has a separate training script. Same input format, different
flags.

## Architecture

- Shared multi-head self-attention across all layers (pre-norm)
- Two completely separate FFN blocks per layer (donor / acceptor) with
  separate LayerNorms; task routing is hard and deterministic
- (v3s only) Learned 5-species embedding summed into the input. Randomly
  masked to `Other` with 10% probability during training so the model is also
  usable for unseen species.
- Two separate linear classification heads (one per task)
- Configurable logit-extraction mode (`--logits CLS | meanpool | sites`)

## Pipeline overview

```
GTF/GFF3 + FASTA  ──>  make_test_data_from_{gtf,gff3}.py  ──>  per-site TSV
                                                                  │
       ┌──────────────────────────────────────────────────────────┘
       ▼
  (training only — concatenate with negatives, label rows)
       │
       ▼
                  ┌─────────────────────────────────────────┐
                  │ ssbert_v3s.py        (with species)     │
                  │ ssbert_v3s_nospf.py  (no species)       │ ──>  best.pt
                  └─────────────────────────────────────────┘
                                                                  │
       ┌──────────────────────────────────────────────────────────┘
       ▼
                  ┌─────────────────────────────────────────────────┐
                  │ score_splice_sites_tsv_v3s.py        (species)  │
                  │ score_splice_sites_tsv_v3s_nospf.py  (no spec.) │ ──>  per-transcript scores
                  └─────────────────────────────────────────────────┘
```

The trainer and scorer must match: a `v3s` checkpoint can only be scored by
`score_splice_sites_tsv_v3s.py`, and a `v3s_nospf` checkpoint can only be
scored by `score_splice_sites_tsv_v3s_nospf.py`.

## Installation

Requires Python 3.9+. A CUDA-capable GPU is recommended for training; scoring
is fast on CPU for small inputs.

```bash
pip install -r requirements.txt
```

Main dependencies: PyTorch, NumPy, BioPython, tqdm, setproctitle, scikit-learn
(metrics during training).

## Usage

### 1. Extract splice-site windows

> **Match the window args to your checkpoint.** All 100 bp pretrained
> checkpoints use the asymmetric `3 bp exon + GT/AG + 95 bp intron` layout
> (args shown below). The 400 bp nospf checkpoint uses a *centered* layout
> (`199 bp + GT/AG + 199 bp`): pass `--donor_len 400 --donor_left 199
> --acceptor_len 400 --acceptor_right 199` instead.

From a GTF (e.g. RefSeq):

```bash
python3 scripts/make_test_data_from_gtf.py \
    --fasta   genome.fna \
    --gtf     annotations.gtf \
    --out_tsv test_sites.tsv \
    --donor_len 100 --donor_left 3 \
    --acceptor_len 100 --acceptor_right 3
```

From a GFF3 (e.g. miniprot output):

```bash
python3 scripts/make_test_data_from_gff3.py \
    --fasta   genome.fna \
    --gff     annotations.gff3 \
    --out_tsv test_sites.tsv \
    --donor_len 100 --donor_left 3 \
    --acceptor_len 100 --acceptor_right 3
```

Each output TSV has one row per donor + one row per acceptor per intron:

```
transcript_id  gene_id  site_type  intron_index  chrom  strand  boundary_pos  seq  [species]
```

`--donor_len` / `--acceptor_len` set the window length. `--donor_left` /
`--acceptor_right` set how many exonic-context bases on the upstream (donor)
/ downstream (acceptor) side. The 100 bp example above gives donor =
`3 bp exon + GT + 95 bp intron`, acceptor = `95 bp intron + AG + 3 bp exon`.

The same TSV is used for both training (concatenate positives + negatives,
add a `label` column) and inference.

### 2A. Train — multi-species (v3s)

Pass one positive and one negative TSV per organism, plus matching
`--species` labels:

```bash
python3 scripts/ssbert_v3s.py \
    --pos      dmel.pos.tsv  mmus.pos.tsv  hsap.pos.tsv \
    --neg      dmel.neg.tsv  mmus.neg.tsv  hsap.neg.tsv \
    --species  Dmel          Mmus          Hsap \
    --out_dir  v3s_model \
    --k         3 --max_len 100 \
    --epochs    50 --batch_size 256 --lr 3e-4 \
    --loss      focal --focal_gamma 2.0 \
    --logits    sites \
    --amp
```

Supported `--species` values: `Dmel`, `Athal`, `Mmus`, `Hsap`, `Other`.

### 2B. Train — no species (v3s_nospf)

Single positive + negative TSV; no `--species` argument:

```bash
python3 scripts/ssbert_v3s_nospf.py \
    --pos_tsv  pos.tsv \
    --neg_tsv  neg.tsv \
    --out_dir  v3s_nospf_model \
    --k         3 --max_len 100 \
    --epochs    50 --batch_size 512 --lr 3e-4 \
    --loss      focal --focal_gamma 2.0 \
    --logits    sites \
    --amp
```

Best checkpoint by mean(donor_pr_auc, acceptor_pr_auc) is saved to
`<out_dir>/best.pt`.

### 3A. Score — multi-species (v3s)

```bash
python3 scripts/score_splice_sites_tsv_v3s.py \
    --in_tsv   test_sites.tsv \
    --ckpt     v3s_model/best.pt \
    --out_tsv  test_sites_scored.tsv \
    --species  Hsap \
    --batch_size 1024
```

`--species` selects which species embedding to use at inference time. Use
`Other` for an organism not in the training set.

### 3B. Score — no species (v3s_nospf)

```bash
python3 scripts/score_splice_sites_tsv_v3s_nospf.py \
    --in_tsv   test_sites.tsv \
    --ckpt     v3s_nospf_model/best.pt \
    --out_tsv  test_sites_scored.tsv \
    --batch_size 1024
```

Both scorers emit one row per transcript:

```
transcript_id  min_intron_index  Score_donor  Score_acceptor  min_donor_times_acceptor
```

`min_donor_times_acceptor` is the canonical one-score-per-transcript summary —
the worst intron in the transcript by the product of its donor and acceptor
probabilities. Useful for transcript-level ranking.

## Logit-extraction modes

`--logits` selects how the classification representation is pooled from the
transformer output:

| mode | behavior |
|---|---|
| `CLS` | use the `[CLS]` token (default for v3s) |
| `meanpool` | mean over all non-PAD token representations |
| `sites` | mean of the two tokens spanning the GT/AG dinucleotide |

`sites` is generally the strongest mode when the splice-site dinucleotide is
at a known position in the window.

The mode is saved with the checkpoint and applied automatically at scoring
time — no `--logits` flag needed when running the scorer.

## License

MIT — see [LICENSE](LICENSE).
