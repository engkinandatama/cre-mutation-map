# Handoff: state of the code

Written for whoever resumes this repository. It records what runs, what does not, and what
was decided and why. Every claim here was verified on 2026-12-19 by running or reading the
code, not inferred from the documentation.

Read in this order: this file → `docs/DATA.md` → `docs/PROPOSAL.md`.

---

## 1. Project status

**Archived.** Active development ran 7–8 July 2026 (nine commits, all on 2026-07-08) and
stopped. The repository was audited on 19 December 2026, the local working data was deleted,
and these documents were written as the handoff.

It is archived because an audit found the dataset did not measure what the project claimed
and the negative control made the learning task close to trivial. It is not archived because
the question is uninteresting. `docs/PROPOSAL.md` sets out what to do instead.

**Nothing in this repository has been trained.** There is no checkpoint, no fine-tuned
model, and no result beyond a single k-mer baseline run.

---

## 2. What actually runs

| Component | State | Notes |
|---|---|---|
| `src/models/baseline.py` | **Works** | k-mer logistic regression, k=6 → 4,096 features |
| `src/data/preprocess.py` | **Works** | Loading, cleaning, stratified 70/15/15 split |
| `src/data/dataset.py` | **Works** | PyTorch `Dataset`, tokenises via HF AutoTokenizer |
| `src/training/train_baseline.py` | **Works** | The only training path that has ever produced output |
| `tests/` | Partial | 13 test functions across 3 files; `test_encode.py` has one |
| `src/training/trainer.py` | **Broken** | Has never run. See §3. |
| `nextflow/main.nf` | **Broken** | Does not compile. See §3. |
| `huggingface/app.py` | **Stub** | Returns a hardcoded string. See §3. |
| `src/inference/` | **Empty** | Only `__init__.py`. No `mutagenesis.py`. |
| `src/evaluation/` | **Empty** | Only `__init__.py`. No `metrics.py`, no `interpretability.py`. |

Total: 688 lines of Python across 14 files, of which 6 are one-line `__init__.py`.

The two empty directories are the ones that would have contained the project's actual
contribution. In-silico saturation mutagenesis — the thing in the project's title — was
never written.

---

## 3. Known defects, in priority order

### 3.1 The dataset measures CTCF, not DNase accessibility

Severity: **fatal to the original framing.** Full detail in `docs/DATA.md` §1.

`scripts/prepare_encode.py` hardcodes accession `ENCFF396BZQ` under a comment reading
`# Example accession`. That accession is CTCF ChIP-seq (`ENCSR000EGM`, Snyder lab), verified
against the ENCODE API; the local file's md5 matched the portal record exactly. The README,
`plan/init-plan.md`, and the code's own docstrings all say DNase-seq.

Fix: verify the assay programmatically before use. One HTTP request
(`docs/DATA.md` §4A has the snippet).

### 3.2 Negative control makes the task trivial

Severity: **fatal to every downstream stage.** Full detail and remedies in `docs/DATA.md` §3–4.

GC content alone reaches ROC-AUC 0.748. The k-mer baseline reaches 0.783. The model learns
base composition, not regulatory grammar.

Do not fine-tune anything until the acceptance criterion in `docs/DATA.md` §4B is met.

### 3.3 `src/training/trainer.py` has never executed

`AutoModel` is called at line 67 but never imported — it appears only inside a comment at
line 65. The script raises `NameError` on first reach.

Related problems in the same file, which will surface once the import is fixed:

- `get_peft_model(model, peft_config)` is applied to a custom `nn.Module`
  (`DNABERTVariantPredictor`) with `TaskType.SEQ_CLS`. PEFT has no way to know that
  `self.classifier` is a head that must be trained and saved. The classifier risks being
  frozen, or omitted by `save_model`. Use `AutoModelForSequenceClassification` instead of the
  hand-rolled wrapper.
- `evaluation_strategy` is the pre-4.46 argument name. Fine against the pinned
  transformers 4.36, breaks on current releases.
- Model identity is inconsistent with the plan. `plan/init-plan.md` §3 records a decision to
  move to Nucleotide Transformer because DNABERT-2 conflicts with PyTorch 2.x, but
  `config/default.yaml` and `src/models/dnabert_wrapper.py` still point at
  `Zhihan1996/DNABERT-2-117M`. The decision was never carried into the code.
- `target_modules: ["query", "value"]` was chosen for BERT-style attention. Confirm the
  actual module names for whichever model is used before assuming the LoRA adapters attach.

### 3.4 `nextflow/main.nf` does not compile

Verified by running it:

```
Error main.nf:17:51: Unexpected input: ''copy''
│  17 |     publishDir [params.outdir, "processed"], mode 'copy'
```

Two errors on that line: the named argument needs a colon (`mode: 'copy'`), and `publishDir`
takes a path, not a list. It should read:

```groovy
publishDir "${params.outdir}/processed", mode: 'copy'
```

The same pattern repeats in the other processes. The pipeline has never run.

### 3.5 `huggingface/app.py` would mislead if deployed

The `predict` function ignores its input and returns the literal string
`"Enhancer Activity Score: 0.85"`. The model-loading lines are commented out.

**Do not deploy this.** A public demo that returns a fabricated score for any input is worse
than no demo, and there is no trained model for it to load.

### 3.6 Splitting leaks across genomic loci

`preprocess.py` uses `train_test_split` on shuffled rows. Locally correlated and repeated
sequence lands on both sides. Split by chromosome instead — `docs/DATA.md` §5.

### 3.7 `results/baseline_encode.json` has no provenance

The file records four metrics and nothing else: no input file, no subset size, no seed, no
k, no split definition, no library versions. It cannot be reproduced exactly or audited. Any
future metrics file should be written with its full configuration attached.

It also reports ROC-AUC as the only threshold-free metric, when the project's own plan had
already identified PR-AUC as the appropriate primary metric for imbalanced data.

### 3.8 `max_length` is 15× larger than needed

`config/default.yaml` sets `max_length: 512`. Sequences are 200 bp, which tokenise to roughly
34 tokens under a 6-mer tokenizer. Setting it to 64 recovers most of the wasted compute and
makes batch sizes of 16–32 fit in 6 GB.

### 3.9 `data/raw/mpra.csv` is synthetic

Generated by `scripts/generate_dummy_data.py` for smoke-testing. It is the default input in
`config/default.yaml` and in `nextflow/main.nf`. It is not a real MPRA dataset and must never
produce a reported number.

### 3.10 README claims an MIT licence with no LICENSE file

Resolved during archival: a LICENSE file was added. Noted here because the mismatch existed
for the project's whole active life.

---

## 4. Decisions made, and why

Recorded so they are not silently re-litigated or silently repeated.

| Decision | Rationale | Status |
|---|---|---|
| Move from DNABERT-2 to Nucleotide Transformer | DNABERT-2 compatibility problems with PyTorch 2.x / transformers 5.x | Decided in the plan, **never implemented in code** (§3.3) |
| Docker with pinned versions | Avoid dependency conflicts; reproducible across laptop, Kaggle, cloud | Implemented, image builds |
| Nextflow over Snakemake | Author already knew Snakemake; Nextflow was an explicit learning goal | Skeleton written, does not compile (§3.4) |
| QLoRA over full fine-tuning | 6 GB VRAM constraint | Configured, never run |
| 200 bp sequence windows | Conventional for regulatory elements | Retained, but note this is what makes the task non-competitive with long-context models — `docs/PROPOSAL.md` §1 |
| Random genomic negatives | Convenience | **Reversed.** This is defect 3.2. |
| Abandon GWAS novel-variant discovery | Not supportable from a single-cell-line 200 bp model | Decided at archival; `docs/PROPOSAL.md` §4 |
| Delete local working data | 26 MB of CSVs plus 3.1 GB hg38, all reconstructible from accession + md5 | Done; `docs/DATA.md` §6 covers rebuild |

---

## 5. Environment

The conda environment `cre-mutation` (Python 3.10) existed locally and is not part of the
repository. Rebuild from `requirements.txt`, or preferably use Docker, since the plan records
dependency conflicts as the reason Docker was introduced.

```bash
docker build -t cre-mutation-train:latest -f docker/Dockerfile .
./scripts/train_docker.sh
```

Pinned versions, per `plan/init-plan.md` §4: PyTorch 2.1.0 (CUDA 11.8), transformers 4.36.0,
PEFT 0.7.0, bitsandbytes 0.41.0. These were reported as tested together; they are now about
six months stale and the pinning should be revisited rather than trusted.

Scoped hardware: Intel i7-13620H, 16 GB RAM, RTX 4050 Laptop 6 GB VRAM. Compute budget in
`docs/PROPOSAL.md` §5.

---

## 6. If you are resuming this

A suggested order, cheapest and most informative first.

1. **Read `docs/DATA.md` §3.** Understand the artifact before touching anything. If you
   disagree with the conclusion, the diagnostics are cheap to recompute — do that first.
2. **Rebuild the data properly** (`docs/DATA.md` §4). Decide between fixing the assay and
   matching negatives (Option B) or switching to `signalValue` regression (Option C). Option C
   is recommended and removes the defect class entirely.
3. **Re-run the k-mer baseline with the GC-only floor beside it.** This is hours of CPU and it
   tells you whether the task is now real. A drop to ~0.6 is success, not regression.
4. **Only then** fix `trainer.py` (§3.3) and fine-tune. Fix `max_length` first (§3.8).
5. Fix Nextflow (§3.4) when you need orchestration, not before. It is not required at this
   data scale.
6. Leave `huggingface/app.py` alone until there is a model worth serving.

Do not start by fixing the broken code. The broken code is not the problem; the dataset is.
Fixing `trainer.py` first produces a working pipeline that trains a GC detector, which is the
exact failure this archival was meant to prevent.

---

## 7. What was genuinely achieved

Worth recording, because an archived project reads as a total loss when it is not.

- A complete, conventionally-organised ML research scaffold — Docker, Hydra config, pytest,
  package layout, CI-ready structure — built in two days.
- A working k-mer baseline with an end-to-end data path from raw CSV to metrics file.
- Three of the plan's four stated learning goals were at least partly met: Docker configured
  and building, Nextflow structure written (if not working), HF Spaces app scaffolded.
- A quantified, reproducible finding about negative-set construction that is the most
  scientifically useful artifact in the repository, and the basis of Aim 1 in
  `docs/PROPOSAL.md`.

The project stopped before any GPU time was spent on a flawed dataset, and before any result
was published or deployed. That is the correct place to stop.
