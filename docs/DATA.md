# Data provenance and known defects

This document records exactly where the dataset in this repository came from, what
is wrong with it, and how to rebuild it correctly. Read it before regenerating any
data or trusting any number in `results/`.

The raw data files are **not** in version control (see `.gitignore`) and were deleted
when the project was archived. Everything needed to reconstruct them byte-for-byte is
recorded below.

---

## 1. What the dataset actually is

The repository's README, `plan/init-plan.md`, and inline comments all describe the
positive class as **DNase-seq peaks**. That is incorrect. The file that was downloaded
and used is CTCF ChIP-seq.

Verified against the ENCODE portal on 2026-12-19:

| Property | Value |
|---|---|
| File accession | `ENCFF396BZQ` |
| Experiment | `ENCSR000EGM` |
| Assay | **ChIP-seq (CTCF)**, not DNase-seq |
| Biosample | K562 (`EFO_0002067`) |
| Lab | Michael Snyder, Stanford |
| Output type | optimal IDR thresholded peaks |
| Assembly | GRCh38 |
| Format | bed narrowPeak, gzipped |
| File size | 912,199 bytes |
| md5 | `ec6d58713b0306f762dbc4cab091df71` |
| Experiment released | 2012-05-14 |
| File created | 2016-11-02 |

The local copy at `data/raw/K562_peaks.bed.gz` was byte-identical to the ENCODE record
(md5 and size both matched), so there is no ambiguity about which file was used.

**How the error happened.** `scripts/prepare_encode.py` hardcodes an accession
dictionary annotated `# Example accession`. The placeholder was never replaced with a
verified DNase-seq accession, and nothing in the pipeline checks that the downloaded
file's assay matches the intended one.

**Why it matters.** CTCF is an architectural and insulator protein. Its binding sites
are a specific and biologically interesting class of regulatory element, but they are
not a general marker of promoter or enhancer activity. Any model trained on this data
predicts *CTCF occupancy*, and describing its output as "regulatory activity" or
"variant effect on regulatory DNA" overstates what was measured.

---

## 2. How the derived files were built

`scripts/prepare_encode.py` produced three CSVs, all with columns
`sequence,label,activity`:

| File | Rows | Size | Content |
|---|---|---|---|
| `encode_active.csv` | 30,000 | 6,380,169 B | label=1, `activity` = narrowPeak signalValue |
| `encode_inactive.csv` | 30,000 | 6,210,024 B | label=0, `activity` = 0.0 |
| `encode_k562.csv` | 60,000 | 12,590,169 B | the two above concatenated, shuffled with `random_state=42` |

**Positives.** The BED contains 57,244 peaks. They were sorted by `signalValue`
descending and the top 30,000 taken. Each sequence is 200 bp centred on the peak
midpoint, extracted from hg38 with `pyfaidx`, uppercased, and dropped if it contained
any `N` or came out the wrong length.

Note that 36,503 of the 57,244 peaks are exactly 240 bp wide — IDR peak calling emitted
a fixed width for most of them. Taking a 200 bp window from the centre of a 240 bp
fixed-width call means the window position carries almost no information; it is not
anchored on the CTCF motif itself.

`signalValue` ranges from 6.44 to 592.74 (mean 104.71). This column was preserved as
`activity` for positives and is the most underused asset in the dataset — see §4.

**Negatives.** Uniformly random 200 bp windows from chr1–chr22, chrX, chrY, rejected
only if they contained an `N`. No matching of any kind: not GC, not repeat content, not
chromatin state, not distance to genes. Random genomic background is overwhelmingly
inactive, so these are "true" negatives in a trivial sense — and that is exactly the
problem.

**Reference genome.** UCSC hg38, full analysis set including alts and randoms, from
`https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz` (~3.1 GB
uncompressed). Only the index `hg38.fa.fai` survived in the repository; the FASTA was
deleted. The index confirms the expected contigs (`chr1` = 248,956,422 bp, plus
`*_random` and `*_alt` scaffolds), so a fresh download of the same URL reproduces it.

---

## 3. The negative-control defect, quantified

This is the finding that stopped the project, and it is the main reason this document
exists. Measured directly on `encode_k562.csv` before deletion:

| Measure | Positives (n=30,000) | Negatives (n=30,000) |
|---|---|---|
| Mean GC fraction | 0.5126 | 0.4144 |
| CpG observed/expected | 0.340 | 0.215 |
| CTCF core motif proxy present | 58.4% | 28.8% |

The motif proxy is a crude regex over `CCCTC` / `GAGGG` and two fragments of the CTCF
M1 consensus on both strands. It is not a real motif scan — treat the 58.4/28.8 split as
an order-of-magnitude indication, not a measurement.

**GC content alone, as a single feature, separates the classes with ROC-AUC 0.748**
(rank-based calculation over all 60,000 sequences).

The k-mer logistic-regression baseline in `results/baseline_encode.json` achieves:

```json
{"recall": 0.6488, "precision": 0.7563, "f1": 0.6984, "roc_auc": 0.7833}
```

So the entire k-mer feature set buys **0.035 AUC over counting G and C**. The baseline
is, to a first approximation, a GC detector.

### Why this invalidates everything downstream

A model trained on this split learns to recognise GC-rich, CpG-rich sequence. Fine-tuning
a 100M-parameter foundation model on it would produce a more accurate GC detector, not a
regulatory grammar model. The consequences compound along the planned pipeline:

- **Saturation mutagenesis** would report that G→A and C→T substitutions reduce the score
  at essentially every position, because that is what moves GC content. The resulting
  "base-resolution sensitivity map" would be close to uniform and would carry no
  positional information.
- **GWAS validation** would fail, or worse, appear to half-succeed. Disease-associated
  variants are enriched in regulatory regions, which are GC-rich, so a GC detector will
  show some spurious correlation with GWAS variants. That is a confound presented as a
  result.
- **Reported metrics would be inflated** relative to any honest regulatory-activity task,
  and not comparable to published numbers.

None of this is specific to this repository. Random genomic background as a negative set
is a recurring pitfall in sequence-based regulatory modelling, which is why established
tools ship explicit background matching.

---

## 4. How to rebuild the data correctly

Four options, roughly in increasing order of how much they fix.

### Option A — fix the assay, keep binary classification

Replace the placeholder accession with a verified DNase-seq or ATAC-seq experiment for
K562 and assert the assay before use. Search the ENCODE portal rather than reusing an
accession from any document, including this one, and record `accession`,
`assay_term_name`, `output_type`, `assembly`, and `md5sum` in the output alongside the
data.

Add a guard to `prepare_encode.py` that fetches
`https://www.encodeproject.org/files/<ACCESSION>/?frame=object` and fails loudly if
`assay_term_name` is not what the caller asked for. The cost of this check is one HTTP
request; the cost of skipping it was this project.

This fixes the label semantics. It does **not** fix the negative control.

### Option B — matched negatives (minimum bar for a binary task)

Negatives must be matched to positives on the properties you do not want the model to
use. At minimum GC content and repeat fraction, ideally dinucleotide composition and
chromosome of origin.

The reference implementation is `genNullSeqs` in the gkmSVM R package, which samples the
genome for a negative set matched on GC content, length, and repeat fraction, with a
default matching tolerance of 0.02 and one negative per positive. Either call it directly
or reimplement its logic; do not hand-roll an unmatched sampler again.

Better alternatives to random genomic windows, in rough order of preference:

1. **Flanking regions** — windows a fixed distance (e.g. 10–50 kb) from each peak, on the
   same chromosome, outside any called peak. Inherits local GC and repeat context almost
   for free.
2. **Dinucleotide-shuffled positives** — each positive shuffled preserving dinucleotide
   frequencies. Destroys motif grammar while holding composition exactly constant. This is
   the strictest composition control available and the cleanest test of whether a model has
   learned grammar rather than base counts.
3. **GC-matched genomic sampling** — `genNullSeqs`-style, as above.
4. **Accessible-but-unbound regions** — for a TF task like CTCF, DNase/ATAC peaks *without*
   the TF bound. This is the most biologically meaningful negative set and the hardest task.

**Acceptance criterion before any fine-tuning.** Recompute the two diagnostics in §3 on the
rebuilt dataset:

- GC-only ROC-AUC must fall to approximately 0.5.
- The k-mer baseline must beat GC-only by a margin that is clearly larger than the 0.035
  observed here.

If the k-mer baseline drops to around 0.6, that is the **desired** outcome: it means the
task is now genuinely hard and the remaining signal is sequence grammar rather than
composition. Do not treat the drop as a regression.

### Option C — regression on signalValue (recommended)

Drop binary classification entirely and regress on `signalValue`, which is already in the
`activity` column for positives. Within-peak quantitative variation is not explainable by
GC content alone, so the GC shortcut largely disappears, and no negative set is needed at
all — which removes the entire class of defect described in §3.

This is also closer to what the project claims to care about. Variant effect is a question
about *change in activity*, which is a quantitative notion; a binary active/inactive label
cannot express it.

Caveats to handle: `signalValue` needs normalisation (log transform, or quantile within
experiment), it is not calibrated across experiments, and held-out evaluation must still
be split by chromosome (§5).

### Option D — use a measured variant-effect dataset

If the goal is specifically variant effect rather than activity prediction, train or
evaluate on data where variant effects were actually measured — MPRA saturation
mutagenesis, or allele-specific binding data. The repository contains
`data/raw/mpra.csv`, but note that this is **synthetic dummy data** generated by
`scripts/generate_dummy_data.py` for pipeline smoke-testing. It is not a real MPRA
dataset and must never be used to produce a reported result.

---

## 5. Splitting

The current pipeline uses `train_test_split(..., random_state=42)` on shuffled rows. For
genomic sequence this leaks: paralogous, repeated, and locally correlated sequence appears
on both sides of the split, and 240 bp peaks from the same locus can straddle it.

Split by **chromosome**, holding out whole chromosomes for validation and test. A common
convention is to reserve a pair such as chr8 and chr9 for test and another for validation,
but any disjoint-by-chromosome scheme is defensible as long as it is fixed before any
modelling and recorded. The held-out test set must not be examined until final evaluation.

---

## 6. Regenerating from scratch

```bash
# 1. Reference genome (~3.1 GB uncompressed, ~938 MB download)
cd data/raw
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
gunzip hg38.fa.gz
cd ../..

# 2. Peaks. Verify the assay BEFORE using the file.
curl -s -H "Accept: application/json" \
  "https://www.encodeproject.org/files/<ACCESSION>/?frame=object" \
  | python -c "import json,sys; d=json.load(sys.stdin); print(d['assay_term_name'], d['output_type'], d['assembly'], d['md5sum'])"

# 3. Build the dataset (edit the accession and the negative-set strategy first)
python scripts/prepare_encode.py
```

To reproduce the original, defective dataset exactly — only useful for verifying the
numbers in §3 — use accession `ENCFF396BZQ` and the script as committed. It is
deterministic apart from negative sampling, which calls `np.random` without a seed, so
the negatives will differ run to run while their GC distribution will not.

---

## 7. Checksums

```
ENCFF396BZQ.bed.gz  ec6d58713b0306f762dbc4cab091df71  912199 bytes
```

Derived CSVs were not checksummed before deletion. Row counts and byte sizes are in §2 and
are sufficient to confirm a rebuild of the positives; negatives are unseeded and will not
reproduce byte-for-byte.

---

## 8. Licensing and reuse

ENCODE data is open and redistributable with attribution to the ENCODE Consortium and the
producing lab (Snyder lab, for `ENCSR000EGM`). UCSC hg38 is likewise freely available.
Neither is committed here: an accession plus an md5 is a better archival record than a
copy of the bytes, and it keeps the repository small.

Cite the ENCODE Consortium and the specific experiment accession in any publication, as
the portal's data-use policy requests.
