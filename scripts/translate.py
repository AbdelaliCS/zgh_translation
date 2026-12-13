"""Translate a text file line by line with an NLLB-style model.

Reusable for every model in this project (baseline now, fine-tuned models later).
Runs on GPU (fp16) if available, otherwise CPU.

Language codes are NLLB codes. For convenience `zgh_Tfng` is accepted and
mapped to NLLB's `tzm_Tfng` (see CLAUDE.md for why).

Example (baseline, first 50 lines, English -> zgh), PowerShell:
    python -X utf8 scripts/translate.py `
        --src-file data/raw/flores_plus/devtest.eng_Latn.txt `
        --src-lang eng_Latn --tgt-lang zgh_Tfng `
        --out outputs/baseline/devtest.eng_Latn-zgh_Tfng.txt --limit 50
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Our name for the language -> the code NLLB actually knows
LANG_ALIASES = {"zgh_Tfng": "tzm_Tfng"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="facebook/nllb-200-distilled-600M",
                   help="HF model id or local folder (default: untouched NLLB-600M)")
    p.add_argument("--src-file", required=True, help="input text, one sentence per line")
    p.add_argument("--src-lang", required=True, help="e.g. eng_Latn or zgh_Tfng")
    p.add_argument("--tgt-lang", required=True, help="e.g. zgh_Tfng or eng_Latn")
    p.add_argument("--out", required=True, help="output file, one translation per line")
    p.add_argument("--beams", type=int, default=4, help="beam size (fixed at 4 for comparable scores)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="sentences per batch (default: 32 on GPU, 8 on CPU)")
    p.add_argument("--max-new-tokens", type=int, default=256, help="max length of each translation")
    p.add_argument("--limit", type=int, default=None, help="only translate the first N lines (for timing/tests)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src_lang = LANG_ALIASES.get(args.src_lang, args.src_lang)
    tgt_lang = LANG_ALIASES.get(args.tgt_lang, args.tgt_lang)
    print(f"Direction: {args.src_lang} -> {args.tgt_lang}  (NLLB codes: {src_lang} -> {tgt_lang})")

    # --- Read input ---
    lines = Path(args.src_file).read_text(encoding="utf-8").splitlines()
    if args.limit:
        lines = lines[: args.limit]
    print(f"Sentences: {len(lines)}")

    # --- Load model ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32  # fp16 halves GPU memory
    batch_size = args.batch_size or (32 if device == "cuda" else 8)
    print(f"Device: {device}, dtype: {dtype}, beams: {args.beams}, batch size: {batch_size}")

    tok = AutoTokenizer.from_pretrained(args.model, src_lang=src_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    # The target language is chosen by forcing its code as the first generated token
    tgt_id = tok.convert_tokens_to_ids(tgt_lang)
    if tgt_id == tok.unk_token_id:
        raise SystemExit(f"Model does not know target language code {tgt_lang}")

    # --- Translate ---
    # Sort by length so each batch has similar-length sentences (much less padding,
    # so faster), then put translations back in the original order at the end.
    order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
    results = [""] * len(lines)

    start = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        batch = [lines[i] for i in idx]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                forced_bos_token_id=tgt_id,
                num_beams=args.beams,
                max_new_tokens=args.max_new_tokens,
            )
        decoded = tok.batch_decode(out, skip_special_tokens=True)
        for i, text in zip(idx, decoded):
            results[i] = " ".join(text.split())  # one line per sentence, no stray newlines

        done = min(b + batch_size, len(order))
        print(f"  {done}/{len(order)}  ({time.time() - start:.0f}s)", flush=True)

    elapsed = time.time() - start
    print(f"Done in {elapsed:.0f}s ({elapsed / max(len(lines), 1):.2f}s per sentence)")

    # --- Write output ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(results) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")

    # A few examples to read by eye
    for i in range(min(3, len(lines))):
        print(f"\n[{i}] src: {lines[i]}\n[{i}] out: {results[i]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # so Tifinagh prints even when output is redirected
    main()
