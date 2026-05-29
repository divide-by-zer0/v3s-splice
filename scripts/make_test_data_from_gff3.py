#!/usr/bin/env python3
'''
Extract splice-site windows from a GFF3 file (e.g. miniprot output) for
SS-BERT scoring.

Reads exon features; uses the Parent= attribute value as transcript_id.
Output TSV format is identical to make_test_data_from_gtf.py.

Example run:
python scripts/make_test_data_from_gff3.py \
  --fasta  raw_files/Dmel/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna \
  --gff    score_data/Dmel/GCF_000001215.4_Release_6_plus_ISO1_MT_genomic.fna.palign.fixed.gff \
  --out_tsv test_data/Dmel/test_data_palign_100bp.tsv \
  --donor_len 100 --donor_left 3 \
  --acceptor_len 100 --acceptor_right 3
'''

import argparse
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from Bio import SeqIO


# ----------------------------
# Helpers
# ----------------------------

def parse_gff3_attributes(attr_str: str) -> Dict[str, str]:
    """
    Parse GFF3 attributes column into a dict.
    Example: ID=foo;Parent=bar;identity=88.69
    """
    out = {}
    for part in attr_str.strip().rstrip(";").split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, val = part.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def revcomp(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


@dataclass
class Exon:
    chrom: str
    start: int  # 1-based inclusive
    end: int    # 1-based inclusive
    strand: str
    transcript_id: str
    gene_id: str


def fetch_interval(genome_record, start_1based: int, end_1based: int) -> str:
    return str(genome_record.seq[start_1based - 1: end_1based]).upper()


# ----------------------------
# Coordinate helpers (identical to make_test_data_from_gtf.py)
# ----------------------------

def donor_coords_plus(intron_start: int, left_len: int, right_len: int) -> Tuple[int, int]:
    start = intron_start - left_len
    end = intron_start + right_len - 1
    return start, end


def acceptor_coords_plus(exon_start: int, left_len: int, right_len: int) -> Tuple[int, int]:
    start = exon_start - left_len
    end = exon_start + right_len - 1
    return start, end


def coords_minus(boundary: int, left_len: int, right_len: int) -> Tuple[int, int]:
    start = boundary - (right_len - 1)
    end = boundary + left_len
    return start, end


# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Extract splice-site windows from a GFF3 file for SS-BERT scoring."
    )
    ap.add_argument("--fasta",    required=True, help="Genome FASTA (.fna)")
    ap.add_argument("--gff",      required=True, help="Annotations GFF3")
    ap.add_argument("--out_tsv",  required=True, help="Output TSV for model scoring")

    ap.add_argument("--donor_len",       type=int, default=100)
    ap.add_argument("--donor_left",      type=int, default=3)
    ap.add_argument("--acceptor_len",    type=int, default=100)
    ap.add_argument("--acceptor_right",  type=int, default=3)

    ap.add_argument("--feature", default="exon",
                    help="GFF3 feature type to use (default: exon)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional: limit number of rows written (0 = no limit)")

    args = ap.parse_args()

    donor_right   = args.donor_len    - args.donor_left
    acceptor_left = args.acceptor_len - args.acceptor_right

    genome = SeqIO.index(args.fasta, "fasta")

    tx_exons: Dict[str, List[Exon]] = {}

    with open(args.gff, "r", errors="ignore") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue

            chrom, source, feature, start_s, end_s, score, strand, frame, attrs = fields
            if feature != args.feature:
                continue
            if strand not in ("+", "-"):
                continue

            start = int(start_s)
            end   = int(end_s)
            ad = parse_gff3_attributes(attrs)
            tid = ad.get("Parent")
            if tid is None:
                continue
            gid = tid  # gene_id = same as transcript_id for miniprot output

            ex = Exon(chrom=chrom, start=start, end=end, strand=strand,
                      transcript_id=tid, gene_id=gid)
            tx_exons.setdefault(tid, []).append(ex)

    out = open(args.out_tsv, "w")
    print("\t".join([
        "transcript_id", "gene_id", "site_type", "intron_index",
        "chrom", "strand", "boundary_pos", "seq"
    ]), file=out)

    written       = 0
    skipped_oob   = 0
    skipped_contig = 0

    for tid, exons in tx_exons.items():
        strand = exons[0].strand
        chrom  = exons[0].chrom
        gid    = exons[0].gene_id

        if chrom not in genome:
            skipped_contig += 1
            continue

        if strand == "+":
            exons_sorted = sorted(exons, key=lambda e: (e.start, e.end))
        else:
            exons_sorted = sorted(exons, key=lambda e: (e.start, e.end), reverse=True)

        chr_len = len(genome[chrom].seq)

        for j in range(len(exons_sorted) - 1):
            up = exons_sorted[j]
            dn = exons_sorted[j + 1]

            if strand == "+":
                intron_start = up.end + 1
                exon_start   = dn.start

                d_start, d_end = donor_coords_plus(intron_start, args.donor_left, donor_right)
                a_start, a_end = acceptor_coords_plus(exon_start, acceptor_left, args.acceptor_right)

                if d_start < 1 or d_end > chr_len or a_start < 1 or a_end > chr_len:
                    skipped_oob += 1
                    continue

                donor_seq    = fetch_interval(genome[chrom], d_start, d_end)
                acceptor_seq = fetch_interval(genome[chrom], a_start, a_end)

            else:
                intron_start = up.start - 1
                exon_start   = dn.end

                d_start, d_end = coords_minus(intron_start, args.donor_left, donor_right)
                a_start, a_end = coords_minus(exon_start, acceptor_left, args.acceptor_right)

                if d_start < 1 or d_end > chr_len or a_start < 1 or a_end > chr_len:
                    skipped_oob += 1
                    continue

                donor_seq    = revcomp(fetch_interval(genome[chrom], d_start, d_end))
                acceptor_seq = revcomp(fetch_interval(genome[chrom], a_start, a_end))

            intron_idx = j + 1  # 1-based

            print("\t".join([
                tid, gid, "donor", str(intron_idx),
                chrom, strand, str(intron_start), donor_seq
            ]), file=out)
            written += 1
            if args.limit and written >= args.limit:
                break

            print("\t".join([
                tid, gid, "acceptor", str(intron_idx),
                chrom, strand, str(exon_start), acceptor_seq
            ]), file=out)
            written += 1
            if args.limit and written >= args.limit:
                break

        if args.limit and written >= args.limit:
            break

    out.close()

    print(f"Done. Wrote {written} rows to {args.out_tsv}", file=sys.stderr)
    if skipped_contig:
        print(f"Skipped {skipped_contig} transcripts due to missing contig in FASTA index.",
              file=sys.stderr)
    if skipped_oob:
        print(f"Skipped {skipped_oob} introns due to out-of-bounds window extraction.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
