# Progress log

## Current status
- **Phase:** 0 (Setup)
- **Next step:** Phase 0, step 2: `requirements.txt` + local virtual environment

## Scores (FLORES+ devtest)
| Model | eng→zgh chrF++ | eng→zgh BLEU | zgh→eng chrF++ | zgh→eng BLEU |
|---|---|---|---|---|
| NLLB-600M baseline | – | – | – | – |

## Done
- 2026-12-13: Phase 0, step 1: project skeleton (folders, CLAUDE.md, .gitignore, this log), git repo initialized.

## Decisions
- 2026-12-13: Local machine (Python 3.13.3, no GPU) is for editing and CPU-only
  data work. All GPU work runs on Kaggle.
- 2026-12-13: Code goes to GitHub; Kaggle notebooks clone the repo.
- 2026-12-13: Release is for research use only, so non-commercial data sources are allowed.
  Licenses still get recorded per source.
- 2026-12-13: Data and model files stay out of git (see .gitignore).

## Open items
- Create a Hugging Face account and accept the FLORES+ terms (gated dataset).
  Needed before Phase 1.
