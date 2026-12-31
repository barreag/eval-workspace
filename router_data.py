"""Stdlib-only SHA-256 verified FinQA loader without faiss/numpy imports."""
import hashlib
import json
from pathlib import Path

EXCLUDED = set("ADBE AES AWK GIS JPM KHC LMT MMM NKE".split())


def finqa_cases():
    source = Path("data/finqa.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51":
        raise ValueError("FinQA checksum mismatch")
    for r in json.loads(source):
        ticker = r["id"].split("/")[0]
        if ticker in EXCLUDED:
            continue
        units = {f"text_{i}": t for i, t in enumerate(r["pre_text"] + r["post_text"])}
        header = r["table"][0]
        units["table_0"] = " | ".join(header)
        for i, row in enumerate(r["table"][1:], 1):
            units[f"table_{i}"] = " | ".join(f"{h}: {v}" for h, v in zip(header, row, strict=True))
        yield r["id"], ticker, r["filename"], units, r["qa"]["question"], list(r["qa"]["gold_inds"])
