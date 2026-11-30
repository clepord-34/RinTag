# Human-in-the-Loop (HITL) Retraining Workflow

RinTag incorporates a Human-in-the-Loop (HITL) framework allowing continuous model improvement from community corrections while enforcing strict validation and leakage prevention standards.

---

## 1. Feedback Collection Streams

RinTag supports two complementary feedback channels:

1. **Passive Library Feedback (`rintag.enable_passive_feedback()`)**:
   Runs silently in end-user applications or research pipelines. Sentences containing any token with confidence $< 0.75$ or any out-of-vocabulary (OOV) word are buffered with full sentential context.
2. **Maintainer Active Learning (`demo/hitl_showcase/hitl_feedback_demo.py`)**:
   Runs batch CRF inference over unannotated sentences from the raw corpus, ranks sentences by lowest mean token confidence (uncertainty sampling), and exports the top-$N$ most uncertain sentences for expert review.

---

## 2. Ingestion & Data Hygiene Safeguards

Before any feedback sentence is accepted into training, `scripts/06_hitl.py ingest` executes automated data hygiene checks:

```mermaid
flowchart TD
    RawCSV["Incoming Feedback CSVs"] --> Parse["Parse & Verify Schema"]
    Parse --> CheckSplit["Check against SplitIndex"]
    CheckSplit -->|Exact match in Train/Dev/Test| Reject["REJECT (in_corpus / in_split)"]
    CheckSplit -->|Jaccard Similarity >= 0.80 with Dev/Test| RejectNear["REJECT (near_duplicate_test/dev)"]
    CheckSplit -->|Clean & Unique| TrainSplit["Feedback Training Pool"]
```

- **Leakage Prevention**: Feedback sentences identical or near-duplicate ($J \ge 0.80$) to `dev.csv` or `test.csv` are immediately rejected.
- **Feedback Usage**: All accepted, trainable feedback sentences are used for retraining. Feedback labels are not treated as an evaluation set because uncorrected labels can simply be the model's own predictions.
- **Expert agreement**: Each retraining ingest report records user-versus-validator observed agreement ($P_o$), expected chance agreement ($P_e$), and Cohen's $\kappa$ per feedback CSV. Only tokens with both user corrections and validator tags are compared; results are `null` when the required labels are unavailable or $\kappa$ is undefined.
- **Evaluation**: Model comparisons use the frozen corpus test set; the dev set is reported separately. Neither corpus split is used for retraining.
- **Audit Verification**: `python scripts/06_hitl.py audit` independently checks all ingested sentences against all splits.

---

## 3. Retraining CLI (`scripts/06_hitl.py`)

The HITL lifecycle is controlled via `scripts/06_hitl.py`:

```bash
# 1. Inspect existing versions and feedback pools
python scripts/06_hitl.py status

# 2. Ingest feedback CSVs (validates schema, rejects leakage, writes data/feedback/validated/)
python scripts/06_hitl.py ingest

# 3. Audit for leakage against train, dev, and test sets
python scripts/06_hitl.py audit

# 4. Retrain candidate model (archives candidate as next version in models/)
# Thesis-grade policy requires validator tags:
python scripts/06_hitl.py retrain --label-policy validator

# Rebuild v2 from prototype feedback, then rebuild v3 cumulatively
# from prototype + library feedback using v2 as its parent.
python scripts/06_hitl.py retrain --input prototype_feedback.csv --label-policy validator --parent 1
python scripts/06_hitl.py retrain --input prototype_feedback.csv --input library_feedback.csv --label-policy validator --parent 2

# Experimental diagnostic training without validator tags:
python scripts/06_hitl.py retrain --label-policy user

# 5. Evaluate and generate paired comparison reports
python scripts/06_hitl.py evaluate --version 2
python scripts/06_hitl.py compare

# 6. Verify version reproducibility
python scripts/06_hitl.py verify --version 2

# 7. Guarded promotion to active bundled library model
python scripts/06_hitl.py promote --version 2
```

---

## 4. Label Policies

| Policy | Description | Promotion Eligibility |
|---|---|---|
| `validator` | **Thesis-grade standard.** Only sentences where language experts have verified all tokens (`validator_tag`) are admitted to training. | Eligible for promotion if test metrics improve. |
| `validator_then_user` | Prefers validator annotations; falls back to user corrections when validator tag is absent. | Marked **EXPERIMENTAL**. Promotion requires `--force`. |
| `user` | Uses user corrections where present; otherwise retains the model's tag. | Marked **EXPERIMENTAL**. Promotion requires `--force`. |

## 5. Rebuilt v2/v3 Results

The current validator-labeled run uses prototype feedback for v2 and the cumulative prototype plus library feedback for v3. Each run fits a new CRF on corpus training data plus its accepted feedback; v3 uses v2 as the parent for hyperparameters and includes v2's prototype feedback again, rather than warm-starting CRF weights.

| Version | Feedback used | Feedback train sentences | Test accuracy | Test macro $F_1$ | Test weighted $F_1$ | OOV accuracy |
|---|---|---:|---:|---:|---:|---:|
| v1 | None (baseline) | 0 | 83.00% | 0.8193 | 0.8288 | 69.23% (495/715) |
| v2 | Prototype | 98 | 83.44% | 0.8243 | 0.8334 | 70.54% (498/706) |
| v3 | Prototype + library | 201 | 83.91% | 0.8274 | 0.8381 | 71.96% (503/699) |

User-versus-validator agreement for the feedback used by each retraining:

| Version/source | Paired tokens | $P_o$ | $P_e$ | Cohen's $\kappa$ |
|---|---:|---:|---:|---:|
| v2 / prototype | 630 | 0.9365 | 0.1068 | 0.9289 |
| v3 / prototype | 630 | 0.9365 | 0.1068 | 0.9289 |
| v3 / library | 829 | 0.9795 | 0.1177 | 0.9768 |
| v3 / combined | 1,459 | 0.9609 | 0.1095 | 0.9561 |

On the held-out test set, v2→v3 improved accuracy by 0.0047 and macro $F_1$ by 0.0031 (paired bootstrap 95% CIs: [0.0003, 0.0091] and [-0.0019, 0.0089], respectively; exact McNemar $p=0.0627$). Full test/dev metrics and comparisons are in `experiments/results/hitl/version_comparison.csv` and `pairwise_test.csv`; per-run agreement and training manifests are archived with each version.

---

## 6. Version Comparison Artifacts

Each retraining run outputs paired statistical comparisons in `experiments/results/hitl/`:
- `version_comparison.csv` / `version_comparison.txt`: Accuracy, Macro $F_1$, and 95% bootstrap confidence intervals across the corpus test and dev sets.
- `per_tag_f1_test.csv`: Per-tag $F_1$ deltas between versions.
- `changes_test_v{A}_to_v{B}.csv`: Token-level regressions and improvements.
- `macro_f1_by_version.png`: Longitudinal tracking plot.
