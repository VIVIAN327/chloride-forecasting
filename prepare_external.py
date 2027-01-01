"""Build the exact study modules from separately obtained upstream source trees.

Usage: python -B prepare_external.py --idiff IDIFF_ROOT --wqdl WQDL_ROOT
See docs/EXTERNAL.md. No network access, model imports or training.
"""
import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
CFG = ROOT / "config"
HEADER = '"""Pinned author definitions; dependency imports isolated; no training entry point."""\n'
COMMON = ("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"
          "import numpy as np\nimport math\nfrom math import sqrt\n")
MASK = "from .masking import TriangularCausalMask, ProbMask\n"
MODULES = {
    # destination, upstream relative path, additional imports, selected names
    "idiff/masking.py": ("idiff/utils/masking.py", "", "TriangularCausalMask ProbMask"),
    "idiff/attention.py": ("idiff/src/layers/SelfAttention_Family.py", MASK,
                            "FullAttention AttentionLayer RMSNorm repeat_kv lambda_init_fn DiffAttention_Cursor"),
    "idiff/encoder.py": ("idiff/src/layers/Transformer_EncDec.py", "", "EncoderLayer Encoder"),
    "idiff/embedding.py": ("idiff/src/layers/Embed.py", "", "DataEmbedding_inverted"),
    "idiff/model.py": ("idiff/src/model/iDiffTransformer.py",
                       "from .encoder import Encoder, EncoderLayer\n"
                       "from .attention import DiffAttention_Cursor, AttentionLayer, FullAttention\n"
                       "from .embedding import DataEmbedding_inverted\n", "Model"),
    "wqdl/masking.py": ("idiff/utils/masking.py", "", "TriangularCausalMask ProbMask"),
    "wqdl/attention.py": ("wqdl/SelfAttention_Family.py", MASK, "FullAttention AttentionLayer"),
    "wqdl/encoder.py": ("wqdl/Transformer_EncDec.py", "", "EncoderLayer Encoder"),
    "wqdl/prompt.py": ("wqdl/prompt.py", "import copy\n", "Memory MeteorologyAttention CombinedAttentionConcat"),
    "wqdl/model.py": ("wqdl/model.py", "from . import prompt\nfrom .encoder import Encoder, EncoderLayer\n"
                      "from .attention import FullAttention, AttentionLayer\n",
                      "TimeFeatureEmbedding FlattenHead Transformer_Layer MultiTransformer Prompt_MultiTransformer"),
}


def definitions(src):
    return {n.name: n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def prepare(inputs):
    sources = {}
    with (CFG / "upstream_sources.json").open(encoding="utf-8", newline="") as handle:
        for row in json.load(handle):
            if row["used"] != "yes":
                continue
            group, path = row["package"], row["path"]
            file = inputs[group] / path
            raw = file.read_bytes()
            if sha256(raw).hexdigest() != row["sha256"]:
                raise SystemExit(f"Source differs from archived bytes for {group}/{path}. "
                                 "Check the commit and line endings against config/upstream_sources.json.")
            sources[group + "/" + path] = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if set(sources) != {s[0] for s in MODULES.values()}:
        raise SystemExit("The source list and module definitions differ.")

    outputs = {f"vendor/{p}__init__.py": b"" for p in ("", "idiff/", "wqdl/")}
    for target, (path, extra, names) in MODULES.items():
        source = sources[path]
        nodes = definitions(source)
        parts = [ast.get_source_segment(source, nodes[n]) for n in names.split()]
        adapted = HEADER + COMMON + extra + "\n" + "\n\n".join(parts) + "\n"
        assembled = definitions(adapted)
        for name in names.split():
            if ast.dump(nodes[name]) != ast.dump(assembled[name]):
                raise SystemExit(f"Unexpected change in {target} definition {name}.")
        outputs["vendor/" + target] = adapted.encode("utf-8")

    # Verify every input and output before creating any files. Preserve unrelated files.
    required = json.loads((CFG / "external_modules.json").read_text(encoding="utf-8"))
    helper = "src/scalar_meteorology.py"
    if set(required) != set(outputs) | {helper}:
        raise SystemExit("Unexpected external module list.")
    for name, expected in required.items():
        path = REF / name
        data = outputs[name] if name in outputs else path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise SystemExit("Digest mismatch for reference/" + name)
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"Preserving existing reference/{name}. Use a fresh extraction.")
    for name, data in outputs.items():
        path = REF / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(data)
    for name, expected in required.items():
        if sha256((REF / name).read_bytes()).hexdigest() != expected:
            raise SystemExit("Final digest mismatch for reference/" + name)
    print(f"Verified {len(sources)} upstream sources, {len(MODULES)} derived modules, "
          f"three package markers and the study helper ({len(required)} matching files).")


if __name__ == "__main__":
    if not (ROOT/'PRIVATE_RUN').exists() and not any(k in __import__('sys').argv for k in ('-h','--help')):
        raise SystemExit('Use study.py stage first. Never run on real data in the release tree.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idiff", type=Path, required=True, help="DIFFTransformer_WQ source directory")
    parser.add_argument("--wqdl", type=Path, required=True, help="WaterQualityDL source directory")
    args = parser.parse_args()
    prepare(vars(args))
