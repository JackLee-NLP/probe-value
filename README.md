# Probe-then-Edit

Code and frozen evidence for matched-counterfactual evaluation of
Horizon-2 probing versus greedy direct editing on GSM8K and IFBench.
Commands and paths in this guide assume a Linux environment with Bash.

This release contains only the final experiment path, offline validation, compact frozen
summaries, representative trajectories, and strict finalization-trace evidence. Development
iterations, recovery scripts, raw API logs, caches, HotpotQA, local-model experiments, and
credentials are excluded.

## 1. Clone and create the environment

Replace `<repository-url>` with the GitHub URL and `<repository-name>` with the cloned folder.

```bash
git clone https://github.com/JackLee-NLP/probe-value
cd probe-value-upload
conda env create -f environment.yml
conda activate probe-then-edit
python -m pip install -e . --no-deps
python scripts/prepare_nltk.py
```


The NLTK command downloads `punkt`, `punkt_tab`, `stopwords`, and
`averaged_perceptron_tagger_eng` into `~/nltk_data/` (or the directory set by `NLTK_DATA`).
It is required before IFBench scoring and is safe to run again.

## 2. Verification



```bash
python scripts/verify_release.py
```

Expected final output:

```text
RELEASE CHECK: PASS
```

The command verifies:

- 11 exact-objective assertions and 6/6 production-path behavioral controls;
- 63 regression tests, including complete frozen-fixture replay;
- 100/100 offline replays with one search-action sequence and one terminal prompt;
- strict finalization analysis has only the documented Case A saved-posterior defect;
- Case A's primary Laplace fit, empirical statistics, and Top-3 shortlist reconstruct offline.

Generated validation outputs are written under `results/validation/`. The
historical `results/final_regression.txt` records an earlier run with 39 tests
passed; its source commit is not recorded in the supplied artifact. The current
source snapshot was checked on 2026-12-21: `python scripts/verify_release.py`
completed with `RELEASE CHECK: PASS`, and the regression suite reported 63
collected, 63 passed, 0 skipped, and 0 failed (`python -m pytest tests -q`, run
by the verifier). This check used Python 3.12.7. The declared environment in
`environment.yml` uses Python 3.11, but that Conda environment was unavailable
for this run, so this is not a claim of verification under the declared release
environment. The supplied source tree contains no `.git` metadata; neither the
current release commit hash nor the historical 39-test source commit can be
recovered from this artifact.

## 3. Strict finalization evidence

The supplied strict reruns are under `results/finalization_audit_strict/`. To rerun their
offline analysis:

```bash
python scripts/analyze_strict_finalization.py \
  --results-root results/finalization_audit_strict
```

**Expected nonzero exit:** the analyzer reports `INVALID` because the saved Case A Greedy
checkpoint lacks posterior evidence (`posterior_evidence_present=false`). All other episode
checks pass. This is a pre-existing resume artifact, not a new verification failure.
The release verifier checks this artifact in a temporary copy.

Reconstruct Case A offline:

```bash
python scripts/audit_case_a_posterior.py \
  --output results/validation/case_a_greedy_offline_audit.json
```

Expected status: `PASS`, with zero API calls. The original checkpoint is not modified.

## 4. Paid model reruns

Paid reruns require OpenRouter credits and are not guaranteed to reproduce hosted-model
responses exactly. Use a new output directory; do not overwrite the frozen evidence.

Set credentials in the shell, never in source files.

```bash
export OPENROUTER_API_KEY_GPT_CLAUDE="your-key-for-openai-models"
export OPENROUTER_API_KEY_OTHER="your-key-for-qwen-and-deepseek-models"
```

The same OpenRouter key may be assigned to both variables when applicable.

### Single matched pair

```bash
python scripts/run_threshold_check.py \
  --tasks gsm8k --seeds 11 --planners greedy tvoi \
  --d-select-size 20 --model openai/gpt-4o-mini \
  --results-dir results/rerun_gsm8k_s11 --cold-start --workers 1
```

`tvoi` is the command-line name for canonical Horizon-2. For Qwen or DeepSeek, pass the
corresponding `--model` and `--disable-reasoning`.

### Full experiment stages

Run in this order, using new output directories for a fresh rerun:

```bash
python scripts/run_experiment_package.py gsm8k-10 --execute
python scripts/run_experiment_package.py ifbench-headroom --execute
python scripts/run_experiment_package.py second-task --execute
python scripts/run_experiment_package.py correct-static --execute
python scripts/run_experiment_package.py audit-ifbench
python scripts/run_experiment_package.py second-model \
  --second-model qwen/qwen3.8-flash --execute
python scripts/run_experiment_package.py second-model \
  --second-model deepseek/deepseek-v4.1-flash-1017 --execute
python scripts/run_experiment_package.py mechanism --execute
python scripts/finalize_mechanism.py
```

Important rerun details:

- `gsm8k-10` runs seven new seeds and combines seeds 11/41/67 from the supplied legacy
  `corrected_h2_seed*` and `matched_greedy_seed*` summaries.
- `second-model` writes to `results/experiment_package/second_model/`. After Qwen, rename
  that directory to `second_model_qwen/`; after DeepSeek, rename the new directory to
  `second_model_deepseek/` before downstream analysis.
- `correct-static` expects the preceding `second_task/` raw seed artifacts. Those invalidated
  intermediate artifacts are deliberately not shipped in this compact release. The supplied
  corrected final summary is sufficient for offline review, but a from-scratch full rerun
  must generate `second_task/` first.
- The legacy mechanism spend fields for ratios 0.5 and 1.0 do not reconcile with the
  principal 320-call ledger. This release reports probe counts and terminal outcomes, not
  verified physical-call totals for those configurations.

### Strict diagnostic reruns

```bash
python -u scripts/run_strict_finalization_audit.py \
  --results-root results/strict_reproduction
```

Resume an interrupted strict run:

```bash
python -u scripts/run_strict_finalization_audit.py \
  --results-root results/strict_reproduction --resume-checkpoint
```

These diagnostics use the separate 60/320/60 configuration (maximum 440 calls), fresh API
responses, and shared burn-in within each pair. They are mechanistic illustrations, not
statistical replications of the original 35 pairs.

## 5. Repository map

- `src/probe_then_edit/`: final belief, acquisition, episode, shortlist, selection, and replay code;
- `adapters/`: OpenRouter and local GSM8K/IFBench adapters;
- `scripts/`: experiment, analysis, and validation entry points;
- `tests/`: offline regression and construct-validity tests;
- `data/`, `IFBench/data/`: local experiment datasets;
- `results/experiment_package/`: compact frozen summaries and representative episodes;
- `results/repro_audit/`: validation evidence and complete replay fixture;
- `results/finalization_audit_strict/`: strict-trace evidence and Case A checkpoint.
