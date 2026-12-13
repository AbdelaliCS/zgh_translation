# Progress log

## Current status
- **Phase:** 1 (Baseline)
- **Next step:** Phase 1, step 2: time `translate.py --limit 50` locally, then decide
  local CPU vs Kaggle for the full baseline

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
- 2026-12-13: Phase 1, step 1: FLORES+ downloaded (dev 997, devtest 1012 pairs, aligned).
  Findings on the zgh side (dev+devtest):
  - 33 distinct Tifinagh chars, already NFC. Includes ⴻ (x140) and ⵒ (x13).
  - ~3% of lines contain Latin letters (names/codes like "JAS 39C", "UTC").
  - NLLB tokenizer `<unk>` sources: curly quotes “ ” ‘ ’ (~90 lines), ⵒ (9 lines),
    en/em dashes – — (6 lines). Every other Tifinagh letter is known, incl. ⵯ and ⴻ.
  - Windows gotcha: printing Tifinagh fails when Python's output is piped/redirected
    (cp1252). Use `python -X utf8` or set `PYTHONUTF8=1`.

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
- 2026-12-13: Repo is public so Kaggle can clone it without a token. Nothing secret
  or data goes in git. Commits use the GitHub noreply email (history rewritten once).
- 2026-12-13: Eval settings, fixed for all models: beam size 4, max 256 new tokens,
  references scored as downloaded (no normalization), chrF++ = sacrebleu CHRF(word_order=2).
  Only full-set scores go into reports/scores.csv.
- 2026-12-13: ⴻ (schwa, short "e") is legitimate: keep it in data, don't treat as error.
  NLLB's tokenizer knows it.
- 2026-12-13: ⵒ (yap) is ignored: too rare to matter (13 uses in FLORES), even though
  NLLB can't produce it.
- 2026-12-13: Kaggle environment check (Phase 0, step 3) postponed. `kaggle/check_env.ipynb`
  is ready; run it before (or as the first cell of) the first Kaggle GPU job.

## Data sources
| Source | HF id / URL | License | Use | Status |
|---|---|---|---|---|
| FLORES+ (eng_Latn, zgh_Tfng) | openlanguagedata/flores_plus (gated, auto-approve) | CC BY-SA 4.0 | dev = validation, devtest = final eval only | downloaded 2026-12-13 |

## Open items
- Phase 3 decision: what to do with curly quotes/dashes NLLB can't encode (→ ASCII?).
- Run `kaggle/check_env.ipynb` on Kaggle: confirm Kaggle's Python is >= 3.11 and the
  pinned packages install on top of its GPU torch.
- Create a Hugging Face account and accept the FLORES+ terms (gated dataset).
  Needed before Phase 1.
