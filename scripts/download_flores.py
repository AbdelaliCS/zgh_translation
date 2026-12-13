"""Download the FLORES+ evaluation sets for English and zgh.

FLORES+ (openlanguagedata/flores_plus, CC BY-SA 4.0) is gated on Hugging Face:
accept its terms on the dataset page and run `hf auth login` once first.

Splits:
  dev     -> validation during training
  devtest -> final evaluation ONLY (never train on it, never tune on it)

Output: plain text, one sentence per line. Line N of the English file is the
translation of line N of the zgh file.
  data/raw/flores_plus/{split}.{lang}.txt

Text is saved exactly as downloaded (no Unicode normalization or cleaning);
that happens in Phase 3, so the raw files stay a faithful copy.

Usage:
    python scripts/download_flores.py
"""

from pathlib import Path

from datasets import load_dataset

DATASET = "openlanguagedata/flores_plus"
LANGS = ["eng_Latn", "zgh_Tfng"]
SPLITS = ["dev", "devtest"]
EXPECTED_SIZES = {"dev": 997, "devtest": 1012}  # standard FLORES sizes

# Project root = folder above scripts/, so the script works from any cwd
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "flores_plus"


def download_split(lang: str, split: str) -> tuple[list, list[str]]:
    """Return (sentence ids, sentence texts) for one language and split."""
    ds = load_dataset(DATASET, lang, split=split)

    # Fail clearly if the dataset's columns are not what this script assumes
    for col in ("id", "text"):
        if col not in ds.column_names:
            raise SystemExit(f"{lang}/{split}: no '{col}' column. Columns: {ds.column_names}")

    texts = ds["text"]
    # A newline inside a sentence would shift every later line and break alignment
    for i, t in enumerate(texts):
        if "\n" in t or "\r" in t:
            raise SystemExit(f"{lang}/{split}: sentence {i} contains a line break: {t!r}")
    return ds["id"], texts


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        print(f"\n=== {split} ===")
        data = {lang: download_split(lang, split) for lang in LANGS}

        # Alignment checks: same length and same sentence ids, in the same order
        ids_eng, txt_eng = data["eng_Latn"]
        ids_zgh, txt_zgh = data["zgh_Tfng"]
        if len(txt_eng) != len(txt_zgh):
            raise SystemExit(f"Line counts differ: eng={len(txt_eng)} zgh={len(txt_zgh)}")
        if list(ids_eng) != list(ids_zgh):
            raise SystemExit("Sentence ids differ between eng and zgh: files would be misaligned")

        n = len(txt_eng)
        note = "" if n == EXPECTED_SIZES[split] else f"  (expected {EXPECTED_SIZES[split]}!)"
        print(f"{n} aligned sentence pairs{note}")

        # Write one file per language
        for lang in LANGS:
            path = OUT_DIR / f"{split}.{lang}.txt"
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(data[lang][1]) + "\n")
            print(f"wrote {path.relative_to(OUT_DIR.parent.parent.parent)}")

        # A few samples to read by eye
        for i in range(3):
            print(f"\n[{i}] eng: {txt_eng[i]}")
            print(f"[{i}] zgh: {txt_zgh[i]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
