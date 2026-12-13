# Project: English ↔ Standard Moroccan Tamazight (zgh) translation model

## Goal
Fine-tune facebook/nllb-200-distilled-600M into one bidirectional translator
between English and Standard Moroccan Tamazight (zgh), written in IRCAM Tifinagh.

## Key facts
- NLLB has no zgh code. Use `tzm_Tfng`: its training data was actually zgh
  (OLDI Seed was mislabeled tzm_Tfng, later relabeled zgh_Tfng).
- Target script is Tifinagh only. Latin-script zgh data must be converted
  to Tifinagh (IRCAM mapping + common informal digraphs like ch/gh/kh/3);
  pairs that convert badly get dropped.
- Data sources: OLDI Seed zgh_Tfng (core, high quality), FLORES+ zgh
  (dev = validation, devtest = final eval ONLY, never train on either),
  Tamazight-NLP HF datasets (Pontoon, Weblate, translatewiki: short UI strings),
  collectivat/amazic (Awal parallel + IRCAM monolingual Tifinagh).
- Training runs on Kaggle (free GPU, ~30h/week). Code must run there:
  fp16, modest memory, checkpoints saved so runs can resume.
- Metrics: chrF++ (main) and BLEU via sacrebleu, both directions.

## Environment
- Local: Windows 11, Python 3.13.3, no GPU. Local = editing + CPU-only data work.
- Project folder: `C:\Users\itsab\code\tamazight` (deliberately outside OneDrive).
  GitHub: AbdelaliCS/zgh_translation (private).
- GPU work (eval of full models, training) runs on Kaggle.
- Code lives in a GitHub repo; Kaggle notebooks clone it and call `scripts/`.
- Release target: research use only (non-commercial data sources are acceptable,
  but record every source's license).
- The user speaks zgh and reads Tifinagh: they can judge conversion and
  translation quality directly.

## Repo layout
- `data/raw/<source>/`: untouched downloads (not in git)
- `data/clean/`: cleaning output (not in git)
- `scripts/`: one small script per job
- `kaggle/`: thin notebooks that clone the repo and run scripts
- `reports/`: cleaning reports, eval scores (in git)

## Phases
0. Setup: repo structure, requirements
1. Baseline: score untouched NLLB on FLORES devtest
2. Data collection: download each source separately, note licenses
3. Cleaning: Latin→Tifinagh, Unicode NFC, dedupe, length/language filters,
   FLORES leak check, tokenizer <unk> check, per-source report
4. First fine-tune: bidirectional (each pair used both ways), upweight Seed
5. Back-translation with monolingual Tifinagh text
6. Optional: 1.3B model, hyperparameter tuning
7. Human evaluation with native speakers
8. Release: HF model card + Gradio demo

## How I want to work with you
- I want to learn and stay in control. Do NOT build the whole project at once.
- Work on ONE phase at a time, and within a phase, one small step at a time.
- Before writing code for a step, briefly explain what you'll do and why,
  then wait for my OK.
- Keep scripts small and focused (one script per job), with clear comments.
- After each step, tell me how to run it and what output to expect. I'll run
  it and share the results; we look at them together before moving on.
- When a choice matters (filter thresholds, hyperparameters, what to drop),
  give me the options and trade-offs and let me decide.
- If you're unsure about Tamazight orthography or a dataset's contents,
  say so and suggest how to check. Don't guess.
- Keep PROGRESS.md updated: what's done, current scores, decisions made, next step.
- Git commits: never add a `Co-Authored-By: Claude` line (or any Claude/AI
  attribution) to commit messages or PR descriptions.
