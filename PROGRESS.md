# Progress log

## Current status
- **Phase:** 0 (Setup)
- **Next step:** Phase 0, step 3: run `scripts/check_env.py` on Kaggle (GPU)

## Scores (FLORES+ devtest)
| Model | eng→zgh chrF++ | eng→zgh BLEU | zgh→eng chrF++ | zgh→eng BLEU |
|---|---|---|---|---|
| NLLB-600M baseline | – | – | – | – |

## Done
- 2026-12-13: Phase 0, step 1: project skeleton (folders, CLAUDE.md, .gitignore, this log), git repo initialized.
- 2026-12-13: Pushed to GitHub (AbdelaliCS/zgh_translation, private).
- 2026-12-13: Project moved out of OneDrive to `C:\Users\itsab\code\tamazight`.
- 2026-12-13: Phase 0, step 2: local `.venv` + requirements installed; `check_env.py` passes.
  NLLB knows `tzm_Tfng` (id 256186); sample `ⴰⵣⵓⵍ, ⵜⴰⵎⴰⵣⵉⵖⵜ` tokenizes with 0 `<unk>`
  as `▁ⴰⵣ | ⵓⵍ | , | ▁ⵜⴰ | ⵎⴰⵣⵉⵖⵜ`.

## Decisions
- 2026-12-13: Local machine (Python 3.13.3, no GPU) is for editing and CPU-only
  data work. All GPU work runs on Kaggle.
- 2026-12-13: Code goes to GitHub; Kaggle notebooks clone the repo.
- 2026-12-13: Release is for research use only, so non-commercial data sources are allowed.
  Licenses still get recorded per source.
- 2026-12-13: Data and model files stay out of git (see .gitignore).
- 2026-12-13: Project lives outside OneDrive (venv and data files would make OneDrive
  sync constantly). GitHub is the backup for code; the venv goes in `.venv/` inside
  the project.
- 2026-12-13: Exact version pins in requirements.txt (transformers 5.27.1, datasets 5.2.0,
  sentencepiece 0.2.3, sacrebleu 2.6.0, pandas 3.1.2). torch not pinned there:
  Kaggle keeps its GPU build; locally use the CPU build (torch 2.15.0).
- 2026-12-13: Repo will be public so Kaggle can clone it without a token. Nothing secret
  or data goes in git.

## Open items
- Create a Hugging Face account and accept the FLORES+ terms (gated dataset).
  Needed before Phase 1.
