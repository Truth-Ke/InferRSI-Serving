"""Rebuild with python3 scripts/prepare-gsm8k.py test-00000-of-00001.parquet (requires pyarrow)."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


REVISION = "740312add88f781978c0658806c59bc2815b9866"
SOURCE = f"https://huggingface.co/datasets/openai/gsm8k/resolve/{REVISION}/main/test-00000-of-00001.parquet"
SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
OUTPUT = Path(__file__).resolve().parents[1] / "inferrsi_serving/data/gsm8k.json"


def prepare(rows):
    if len(rows) != 1319:
        raise ValueError("Expected the complete GSM8K main/test split")
    items = []
    for index in random.Random(42).sample(range(len(rows)), 200):
        row = rows[index]
        question = row["question"]
        _, marker, answer = row["answer"].rpartition("####")
        answer = answer.strip().replace(",", "")
        if not marker or not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", answer):
            raise ValueError(f"Invalid reference at row {index}")
        items.append({
            "id": index, "question": question, "answer": answer,
            "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        })
    data = {
        "source": SOURCE, "revision": REVISION, "source_sha256": SHA256,
        "license": "GSM8K-LICENSE", "seed": 42, "id_base": 0, "items": items,
    }
    content = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    OUTPUT.write_bytes(content)
    print(hashlib.sha256(content).hexdigest(), OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help=SOURCE)
    args = parser.parse_args()
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA256:
        parser.error(f"Expected the file from {SOURCE}")
    import pyarrow.parquet as pq

    prepare(pq.read_table(args.parquet).to_pylist())
