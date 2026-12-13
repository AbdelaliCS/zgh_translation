"""Check that the Python environment is ready for this project.

Runs the same way locally (CPU) and on Kaggle (GPU). It:
  1. prints the versions of the key libraries,
  2. says whether a GPU is visible,
  3. downloads ONLY the NLLB tokenizer (a few MB, not the 2.4 GB model),
  4. checks that NLLB knows the `tzm_Tfng` language code we use for zgh,
  5. tokenizes a short Tifinagh phrase and counts <unk> tokens.

Usage:
    python scripts/check_env.py
"""

import sys

import datasets
import pandas
import sacrebleu
import torch
import transformers
from transformers import AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"
ZGH_CODE = "tzm_Tfng"  # NLLB's code; its data was actually zgh (see CLAUDE.md)

# "azul, tamaziɣt": hello, Tamazight (IRCAM Tifinagh)
SAMPLE_TIFINAGH = "ⴰⵣⵓⵍ, ⵜⴰⵎⴰⵣⵉⵖⵜ"


def main() -> None:
    # 1. Versions
    print("Python       ", sys.version.split()[0])
    for lib in (torch, transformers, datasets, sacrebleu, pandas):
        print(f"{lib.__name__:<13}", lib.__version__)

    # 2. GPU
    if torch.cuda.is_available():
        print("GPU          ", torch.cuda.get_device_name(0))
    else:
        print("GPU           none (CPU only)")

    # 3. Tokenizer (cached after the first download)
    print(f"\nLoading tokenizer for {MODEL_NAME} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    # 4. Language code: an unknown code would map to the <unk> id
    code_id = tok.convert_tokens_to_ids(ZGH_CODE)
    ok = code_id != tok.unk_token_id
    print(f"Language code {ZGH_CODE}: id={code_id} {'OK' if ok else 'MISSING'}")

    # 5. Tokenize Tifinagh and look for <unk>
    tok.src_lang = ZGH_CODE
    ids = tok(SAMPLE_TIFINAGH)["input_ids"]
    pieces = tok.convert_ids_to_tokens(ids)
    n_unk = sum(i == tok.unk_token_id for i in ids)
    print(f"Sample: {SAMPLE_TIFINAGH}")
    print(f"Tokens: {pieces}")
    print(f"<unk> count: {n_unk}")

    print("\nAll checks passed." if ok and n_unk == 0 else "\nSOMETHING IS WRONG, see above.")


if __name__ == "__main__":
    main()
