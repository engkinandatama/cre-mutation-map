# Research plan: what this project should become

An internal research plan, not an application. It is written for whoever picks this
repository up next, including the original author returning to it later. Positioning
matters less here than execution, so uncertainty is stated plainly.

**Status:** the original project framing was abandoned in December 2026 after an audit
found it was not defensible. This document explains why, and proposes two directions that
are. Read `docs/DATA.md` first — the preliminary data that motivates Aim 1 is there.

---

## 1. Why the original framing does not work

The project as planned in `plan/init-plan.md` was: fine-tune a genomic foundation model to
predict regulatory activity from 200 bp of sequence, run in-silico saturation mutagenesis
over regulatory regions, validate the high-impact variants against the GWAS Catalog, and
flag novel candidates.

Three problems, in increasing order of seriousness.

**The data measured the wrong thing.** The ENCODE accession used was CTCF ChIP-seq, not
DNase-seq (`docs/DATA.md` §1). Fixable in an afternoon, but it means no result produced so
far describes regulatory accessibility.

**The negative control made the task trivial.** GC content alone separates the classes at
ROC-AUC 0.748; the full k-mer baseline reaches 0.783. The model had almost nothing left to
learn beyond base composition (`docs/DATA.md` §3). Every downstream stage would have
inherited this.

**The scientific territory is already occupied, and by better-equipped models.** Enformer
takes 196 kb of input context to predict thousands of regulatory tracks, and its
variant-effect predictions were benchmarked directly against MPRA saturation-mutagenesis
data for the CAGI5 loci, where they outperformed the challenge's winning entry. Borzoi
extends that approach to RNA-seq coverage. A 200 bp-context model fine-tuned on one cell
line cannot compete on the same task, and a proposal that tries invites the obvious
question of why anyone would use it instead.

Applying the why-not-yet test to the original idea gives the weakest available answer:
nobody fine-tuned DNABERT-2 on K562 DNase peaks specifically because there was no reason
to. That is application-spotting, and in genomics it is thin unless the new setting
stresses the method in some way. It does not here.

**What survives.** Two things. The infrastructure — Docker, Nextflow, Hydra, pytest,
k-mer baseline — is reusable. And the audit itself produced a quantified finding about
negative-control construction, which is the seed of Aim 1 below.

---

## 2. The reframing

The interesting question is not hiding in the original plan's conclusion. It is hiding in
its defect.

The assumption that `prepare_encode.py` encodes without ever stating it is: **random
genomic background is an adequate negative control for regulatory sequence
classification.** It is an assumption a lot of applied work makes silently, it is
load-bearing for the reported performance of any model that makes it, and in this
repository it is measurably false — a 0.748 AUC artifact sitting underneath a 0.783 result.

That is a problematization rather than a gap. It does not require more compute than a
laptop GPU, it has preliminary data already, and it produces a publishable answer whichever
way it comes out.

The second direction accepts the dataset for what it actually is. CTCF is not a
disappointing substitute for DNase — it is a protein whose binding sites have direct,
mechanistically specific consequences when disrupted, and K562 is a chronic myelogenous
leukemia line, so disease relevance does not have to be argued from analogy.

---

## 3. Aims

Two aims. They are independent: Aim 2 uses the dataset Aim 1 produces, but if Aim 1's
central claim turns out to be wrong — that is, if matched negatives change little — Aim 2
proceeds unaffected on the matched data anyway. Neither aim's result is a precondition for
the other's being worth reporting.

### Aim 1 — Quantify how much of the reported performance of sequence-based regulatory classifiers is attributable to negative-set construction

**Gap statement (falsifiable).** No systematic study has measured how much of the
classification performance reported for sequence-based regulatory-element classifiers
survives the replacement of random genomic negatives with composition-matched negatives,
across negative-set construction strategies and model classes.

**What the field has to stop believing if this succeeds.** That performance numbers from
models trained against random genomic background are comparable to each other, or to models
trained against matched background. If the effect is as large as the preliminary data
suggests, a substantial fraction of applied regulatory-genomics benchmarking is measuring
composition, not grammar.

**Design.** One positive set, held fixed. Five negative-set constructions:

1. Random genomic windows (the defective baseline — the control condition)
2. GC- and repeat-matched genomic sampling (`genNullSeqs`-style, tolerance 0.02)
3. Flanking regions, 10–50 kb from each peak, outside any called peak
4. Dinucleotide-preserving shuffles of the positives
5. Accessible-but-unbound regions (DNase/ATAC peaks lacking the TF)

Three model classes per condition, cheapest first: GC content as a single feature; the
existing k-mer logistic regression; a QLoRA fine-tune of Nucleotide Transformer. The first
two are near-free and establish the shape of the effect before any GPU time is spent.

**Primary outcome.** ROC-AUC and PR-AUC per (negative set × model) cell, with the GC-only
single-feature model as the floor in every cell. The quantity of interest is the *margin*
between each model and its GC-only floor, not the absolute AUC.

**Analysis.** Chromosome-disjoint splits fixed in advance (`docs/DATA.md` §5), identical
across all conditions so that the negative set is the only thing varying. Performance
reported as point estimates with confidence intervals from chromosome-level bootstrap, not
as bare numbers. Because the comparison is across 15 cells, the primary contrast is
prespecified as condition 1 versus condition 4 (random versus dinucleotide-shuffled) for the
k-mer model; everything else is secondary and labelled as such.

**Sample size rationale.** Fixed at the available n — 30,000 positives, matched 1:1 — so the
honest form is a detectable-effect statement rather than a power calculation. At n = 60,000
with chromosome-level clustering, an AUC difference of roughly 0.02 is distinguishable, and
the effect the preliminary data implies is an order of magnitude larger than that. The
design is therefore not power-limited; it is limited by how many negative-set constructions
can be built correctly.

**What would refute the hypothesis.** If matched negatives reduce the k-mer baseline's
margin over GC-only by less than 0.02 AUC, the artifact is not important and the aim's
premise is wrong. That result is still worth reporting, and it is the main reason the aim is
safe to attempt.

**Decision point.** Run conditions 1, 2 and 4 with the GC-only and k-mer models first. This
is a few hours of CPU. If the margin does not move, stop and write it up as a negative
result; do not proceed to fine-tuning.

### Aim 2 — Test whether a sequence model trained on CTCF occupancy recovers the directional effect of variants that disrupt CTCF binding

**Gap statement (falsifiable).** It has not been established whether a parameter-efficient
fine-tune of a genomic foundation model, trained only on CTCF ChIP-seq occupancy in a single
cell line, predicts the direction and relative magnitude of allele-specific CTCF binding
effects well enough to be useful for interpreting non-coding variants at insulator sites.

**Why this is worth asking given Enformer exists.** Not a performance claim. Enformer is
better-resourced and has far more context. The question here is about the floor: how much of
the usable signal at CTCF sites is local, recoverable from 200–600 bp, and obtainable on
consumer hardware. If a 6 GB-GPU fine-tune recovers most of the directional signal, that is a
useful statement about where the information lives and about what a lab without cluster access
can do. If it does not, that bounds the claim and is equally informative.

**Design.** Train on `signalValue` as a quantitative target (`docs/DATA.md` §4, Option C)
rather than binary labels — variant effect is a question about change in activity, and a
binary label cannot express it. Evaluate by in-silico mutagenesis restricted to CTCF motif
positions, scored against measured allele-specific binding.

**Primary outcome.** Spearman correlation between predicted and measured allele-specific
binding effect, with the sign-concordance rate reported alongside it. Direction matters more
than magnitude for interpretation, so sign concordance is the outcome that carries the claim.

**Prespecified stratification.** Variants inside the CTCF core motif versus flanking;
strong versus weak peaks by `signalValue` quartile. These are named now and treated as
hypothesis-generating, not powered for.

**What would refute the hypothesis.** Sign concordance not distinguishable from 50%, or
Spearman confidence intervals spanning zero, at motif-proximal variants.

**[NEED: allele-specific CTCF binding data source and access route.]** This is the aim's
critical dependency and it is not resolved. Candidate routes are allele-specific binding
calls derived from the ENCODE K562 ChIP-seq reads against the K562 genotype, or a published
allelic-imbalance callset. Confirm availability and licensing *before* committing to this
aim — controlled-access genomic data applications take months and can fail
(`docs/DATA.md` §8 covers the open data only).

**Fallback if that data cannot be obtained.** Substitute motif-disruption score (the change
in CTCF PWM match between alleles) as a proxy ground truth. Weaker, because it tests
agreement with a motif model rather than with measurement, and the write-up must say so
plainly. It keeps the aim alive but downgrades the claim from validation to consistency.

---

## 4. What is explicitly out of scope

Stating this because the original plan's scope was the thing that broke it.

- **No GWAS novel-variant discovery.** Flagging "novel high-impact candidates" from a
  single-cell-line sequence model is not supportable, and the disclaimer the original plan
  proposed to attach does not fix it. Drop the aim rather than caveat it.
- **No competition with long-context models.** Do not benchmark against Enformer or Borzoi as
  though this were the same task.
- **No pre-training from scratch**, and no model above roughly 200M parameters.
- **No claim about human disease causation** from any result produced here.

---

## 5. Resources

### Hardware the work was scoped for

| Component | Spec |
|---|---|
| CPU | Intel i7-13620H, 16 threads |
| RAM | 16 GB |
| GPU | RTX 4050 Laptop, 6 GB VRAM |
| Storage | 512 GB |

**[NEED: confirm the continuer's hardware.]** Everything below assumes roughly this. The
plan does not require more, and that is deliberate — an aim that needs cluster access is an
aim that stalls.

### Compute budget

Aim 1's first decision point is CPU-only and runs in a few hours. The fine-tuning cells are
the only GPU cost, and they are small: 60,000 sequences of 200 bp tokenise to roughly 34
tokens under a 6-mer tokenizer, so `max_length` should be 64, not the 512 currently in
`config/default.yaml` — a roughly 15× reduction in wasted compute. With that corrected, batch
sizes of 16–32 fit in 6 GB under QLoRA, and a full fine-tune is hours rather than days.

Saturation mutagenesis is cheap and was over-engineered in the original plan: 200 bp × 3
substitutions is 600 forward passes per region, so 100 regions is 60,000 inferences —
minutes. Nextflow parallelisation is not needed for this on technical grounds. It remains
justified if learning Nextflow is a goal, which it was; that is a legitimate reason, but it
should be stated as a training objective rather than a performance one.

Kaggle GPU is almost certainly unnecessary at this scale. The original plan's allocation —
one to two weeks for fine-tuning, three to five days for external validation — had the
proportions backwards. Fine-tuning is the easy part; constructing correct negative sets and
obtaining real validation data is where the time goes.

### Storage

hg38 ~3.1 GB, Docker training image ~5–6 GB, HuggingFace cache ~1 GB. Roughly 10 GB on top
of a ~30 MB repository. Comfortable on 512 GB; the original plan's "tight, monitor storage"
warning was overcautious.

---

## 6. Rigor

The cross-cutting commitments, kept in one place so they are easy to check.

**Held-out data stays untouched.** Chromosome-disjoint test split fixed before modelling,
examined only at final evaluation. In Aim 1 the split is identical across all conditions, so
that the negative set is the only varying factor.

**Prespecified metrics.** PR-AUC is primary for the classification task because the data is
imbalanced by construction in several conditions; ROC-AUC is reported alongside it for
comparability with published work. Note that the archived baseline reported ROC-AUC only,
which the project's own plan had already identified as the wrong primary metric — that
inconsistency should not be repeated.

**Effect estimates with intervals, not bare point estimates.** Bootstrap at the chromosome
level, because sequence within a chromosome is not independent.

**Model selection is multiplicity.** Any hyperparameter search sits inside the
cross-validation loop, not outside it, and the selection procedure is reported.

**The GC-only floor is reported in every cell.** This is the single cheapest rigor device
available here and it is what the original project lacked. No performance number in this
project should ever again be reported without the composition-only baseline next to it.

**Computational resource authentication.** Pinned dependency versions, container image
digests, dataset checksums, and a fixed seed recorded per run. `docs/DATA.md` §7 is the
template.

**Rigor of the prior work this builds on.** The preliminary data in `docs/DATA.md` §3 comes
from a single cell line, a single assay, and a motif proxy that is a regex rather than a
real PWM scan. The GC-only AUC of 0.748 is solid — it is a direct rank computation on the
full dataset. The 58.4% versus 28.8% motif figure is not, and Aim 1 should recompute it with
a proper motif scanner before any version of it is reported.

---

## 7. What "done" looks like

**Aim 1 is done** when the 5 × 3 grid is filled, each cell carries a GC-only floor and a
bootstrap interval, and the write-up states how much of the original 0.783 was composition.
Minimum publishable unit: conditions 1, 2 and 4 with the two cheap models — that alone
answers the question.

**Aim 2 is done** when sign concordance and Spearman correlation against allele-specific
binding are reported with intervals, stratified as prespecified, with the negative result
written up as readily as a positive one.

**The project is done** when a reader can tell, from the repository alone, which numbers are
trustworthy and why. That is the bar the archived version failed, and it is the one worth
holding.

---

## 8. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Allele-specific binding data unobtainable or access denied | High — blocks Aim 2 | PWM-disruption proxy fallback (§3), with the claim downgraded explicitly. Resolve access before starting Aim 2, not during. |
| Matched negatives change nothing | Medium — refutes Aim 1's premise | Decision point at the cheap models. The negative result is reportable and the aim is designed to survive it. |
| Accessible-but-unbound negatives (condition 5) too hard to construct correctly | Low | Drop to four conditions. The primary prespecified contrast does not involve condition 5. |
| The continuer repeats the placeholder-accession error | Low but cheap to prevent | Assay-verification guard in `prepare_encode.py` (`docs/DATA.md` §4A) |
| 6 GB VRAM insufficient after all | Low | `max_length` 512 → 64 recovers ~15×; gradient accumulation beyond that |
| Scope creep back toward GWAS discovery | Medium | §4 exists to be pointed at |

---

## 9. References

**Verify every citation before using any of this in a submitted document.** The entries
below were checked to the extent noted and no further; details such as volume, year, and
exact claims should be confirmed against the papers themselves.

- **gkmSVM / `genNullSeqs`** — negative sets matched on GC content, length, and repeat
  fraction, default tolerance 0.02, `xfold = 1`. Verified against the CRAN reference manual
  and the package paper (Bioinformatics, 2016). This is the concrete reference implementation
  for Aim 1 conditions 2 and 3.
  <https://search.r-project.org/CRAN/refmans/gkmSVM/html/genNullSeqs.html> ·
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC4937197>
- **Enformer** (Avsec et al., Nature Methods 2021) — 196 kb input context, 5,313
  ENCODE/FANTOM5 tracks in 128 bp bins; variant-effect predictions benchmarked on CAGI5
  saturation-mutagenesis MPRA data across 15 loci, outperforming the challenge winner
  (reported P = 0.002). Checked via secondary sources, not the paper itself.
- **Borzoi** (Linder et al., Nature Genetics) — adapts the Enformer architecture to predict
  RNA-seq coverage and scores variant effects across transcription, splicing and
  polyadenylation. **[NEED: confirm year and full citation.]**
- **A caveat worth chasing down** — at least one study reports that Enformer's predicted
  expression tracked observed inter-individual expression poorly in a cohort, below a
  conventional PrediXcan baseline. Relevant to how strongly any sequence-model claim should
  be phrased. **[NEED: locate and read this before citing it.]**
- **DNABERT-2** — <https://huggingface.co/Zhihan1996/DNABERT-2-117M>. Abandoned here for
  PyTorch 2.x / transformers compatibility; see `docs/HANDOFF.md`.
- **Nucleotide Transformer** —
  <https://huggingface.co/InstaDeepAI/nucleotide-transformer-100m-ref-genome>
- **ENCODE** — experiment `ENCSR000EGM`, file `ENCFF396BZQ`.
  <https://www.encodeproject.org/experiments/ENCSR000EGM/>
- **GWAS Catalog** — <https://www.ebi.ac.uk/gwas/>. Retained as a reference only; GWAS-based
  discovery is out of scope (§4).
