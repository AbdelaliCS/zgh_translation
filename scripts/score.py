"""Score translations against references with chrF++ (main metric) and BLEU.

Full-size runs are appended to reports/scores.csv (kept in git) so every score
we ever get stays on record. Partial runs (e.g. --limit 50 tests) are printed
but NOT saved, because they are not comparable with full-set scores.

References are used exactly as downloaded (no normalization), which is the
standard practice and keeps our numbers comparable with published ones.

Example (PowerShell):
    python -X utf8 scripts/score.py `
        --hyp outputs/baseline/devtest.eng_Latn-zgh_Tfng.txt `
        --ref data/raw/flores_plus/devtest.zgh_Tfng.txt `
        --name nllb600m-baseline --split devtest --direction eng-zgh
"""

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "reports" / "scores.csv"
CSV_FIELDS = ["date", "name", "split", "direction", "n_lines", "chrf++", "bleu",
              "hyp_file", "chrf_signature", "bleu_signature"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hyp", required=True, help="model translations, one per line")
    p.add_argument("--ref", required=True, help="reference translations, one per line")
    p.add_argument("--name", required=True, help="label for this model/run, e.g. nllb600m-baseline")
    p.add_argument("--split", required=True, help="dev or devtest")
    p.add_argument("--direction", required=True, help="eng-zgh or zgh-eng")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hyps = Path(args.hyp).read_text(encoding="utf-8").splitlines()
    refs = Path(args.ref).read_text(encoding="utf-8").splitlines()

    if len(hyps) > len(refs):
        raise SystemExit(f"More translations ({len(hyps)}) than references ({len(refs)}): wrong files?")
    partial = len(hyps) < len(refs)
    if partial:
        print(f"NOTE: partial run, scoring first {len(hyps)} of {len(refs)} references. Not saved to CSV.")
        refs = refs[: len(hyps)]

    # chrF++ = character n-grams (good for rich morphology like Tamazight) + word bigrams
    chrf = CHRF(word_order=2)
    bleu = BLEU()
    chrf_score = chrf.corpus_score(hyps, [refs])
    bleu_score = bleu.corpus_score(hyps, [refs])

    print(f"{args.name} | {args.split} | {args.direction} | {len(hyps)} lines")
    print(f"  chrF++: {chrf_score.score:.2f}")
    print(f"  BLEU:   {bleu_score.score:.2f}")

    if partial:
        return

    # Append to the scores table (create it with a header the first time)
    new_file = not CSV_PATH.exists()
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({
            "date": date.today().isoformat(),
            "name": args.name,
            "split": args.split,
            "direction": args.direction,
            "n_lines": len(hyps),
            "chrf++": f"{chrf_score.score:.2f}",
            "bleu": f"{bleu_score.score:.2f}",
            "hyp_file": args.hyp,
            # Signatures record exact metric settings, so scores can be reproduced
            "chrf_signature": str(chrf.get_signature()),
            "bleu_signature": str(bleu.get_signature()),
        })
    print(f"Saved to {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
