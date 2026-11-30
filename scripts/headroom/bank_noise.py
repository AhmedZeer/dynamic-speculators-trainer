"""Sampling-noise floor of adapter variation from the old LoRA bank (CPU only).

The bank (azeeer/eagle3-qwen3-8b-lora-bank-r32-packed-v1, release b0002) holds
20 V/O rank-32 LoRAs: five 1,000-prompt Nemotron subsets per domain, each with
its own seed. Same-domain LoRAs differ only by which prompts (and seed) they
saw, so their spread is the variation a generator could produce from sampling
noise alone. Uses each LoRA's last epoch-01 snapshot (the only epoch all 20 have).

Reports, per module, with dW = (alpha/r) B A compared through Frobenius Grams:
  rho_within[d]   E||dW - mean_d||^2 / ||mean_d||^2 over domain d's 5 LoRAs
  rho_all         the same over all 20 LoRAs
  domain_share    between-domain / total variance of dW (ANOVA on the Gram)
  cos             mean cosine between same-domain and between cross-domain pairs

Usage: python scripts/headroom/bank_noise.py --out DIR
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

from speculators.generator.dynamics import factor_gram, gram_statistics

REPO = "azeeer/eagle3-qwen3-8b-lora-bank-r32-packed-v1"
RELEASE = "b0002"
SCALE = 64 / 32
MODULES = ("v_proj", "o_proj")


def last_snapshot(path):
    with safe_open(path, "pt") as handle:
        keys = list(handle.keys())
        step = sorted({k.split("/", 1)[0] for k in keys})[-1]
        prefix = f"{step}/base_model.model.layers.0.self_attn"
        return step, {m: (handle.get_tensor(f"{prefix}.{m}.lora_A.weight").float(),
                          handle.get_tensor(f"{prefix}.{m}.lora_B.weight").float())
                      for m in MODULES}


def analyse(gram, labels):
    n = len(labels)
    diag = torch.diagonal(gram)
    norms = diag.sqrt()
    cos = gram / (norms[:, None] * norms[None, :])
    same = [(i, j) for i in range(n) for j in range(i + 1, n) if labels[i] == labels[j]]
    cross = [(i, j) for i in range(n) for j in range(i + 1, n) if labels[i] != labels[j]]
    total_mean = gram.mean()
    total_var = diag.mean() - total_mean  # E||x - mean||^2
    within = 0.0
    per_domain = {}
    for d in sorted(set(labels)):
        idx = [i for i in range(n) if labels[i] == d]
        sub = gram[idx][:, idx]
        per_domain[d] = gram_statistics(sub)["rho"]
        within += len(idx) * (torch.diagonal(sub).mean() - sub.mean())
    within /= n
    return {
        "rho_all": gram_statistics(gram)["rho"],
        "rho_within": per_domain,
        "domain_share": float(1 - within / total_var),
        "cos_same_domain": float(sum(cos[i, j] for i, j in same) / len(same)),
        "cos_cross_domain": float(sum(cos[i, j] for i, j in cross) / len(cross)),
        "mean_norm": float(total_mean.sqrt()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if f.startswith(f"releases/{RELEASE}/") and f.endswith("epoch-01.safetensors")]
    labels, factors, sources = [], [], []
    for name in sorted(files):
        domain = name.split("/")[2]
        step, pair = last_snapshot(hf_hub_download(REPO, name, repo_type="dataset"))
        labels.append(domain)
        factors.append(pair)
        sources.append(f"{name}:{step}")
    result = {"repo": REPO, "release": RELEASE, "sources": sources, "modules": {}}
    for module in MODULES:
        gram = factor_gram([f[module] for f in factors], SCALE)
        result["modules"][module] = analyse(gram, labels)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bank_noise.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["modules"], indent=1))


if __name__ == "__main__":
    main()
