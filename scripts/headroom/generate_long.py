"""Long thinking-on responses for the long-horizon headroom sweep (plan step 1).

Prompts come from the decontaminated source used for newdata-v1
(azeeer/dyn-spec-eagle3-newdata-source-v1), restricted to the hardest
sub-domains we have labels for and to rows past the first 6,600 per category
(subsets 0-5 x 1,100 of the 24K release that R01 was trained on):

  math  NuminaMath-1.5 combinatorics, number_theory, inequalities
  code  KodCode (algorithmic exercises with tests)
  stem  TextbookReasoning physics, chemistry

Qwen3-8B (pinned), thinking on, temperature 0.6, top-p 0.95, top-k 20,
response cap 30,000 tokens, max_model_len 32,768. ``--part i/n`` takes every
n-th prompt so several VMs can split one selection deterministically.

Output: one JSON line per prompt with input_ids = prompt + response, a loss
mask over the response, prompt_length and finish_reason, plus provenance.
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

SOURCE = "azeeer/dyn-spec-eagle3-newdata-source-v1"
TARGET, TARGET_REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
USED_PER_CATEGORY = 6600  # 6 subsets x (1,000 train + 100 validation)
FAMILIES = {
    "math": ("math", {"combinatorics", "number_theory", "inequalities"}),
    "code": ("code", {"kodcode"}),
    "stem": ("stem", {"physics", "chemistry"}),
}


def select_prompts(per_family, seed=0, exclude=()):
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    chosen = []
    for family, (split, subs) in FAMILIES.items():
        path = hf_hub_download(SOURCE, f"data/{split}-00000-of-00001.parquet",
                               repo_type="dataset")
        rows = pq.read_table(path).to_pylist()[USED_PER_CATEGORY:]
        pool = sorted((r for r in rows if r["sub_domain"] in subs
                       and sum(m["role"] == "user" for m in r["messages"]) == 1
                       and r["uuid"] not in exclude),
                      key=lambda r: r["uuid"])
        count = per_family[family] if isinstance(per_family, dict) else per_family
        for r in random.Random(f"{seed}/long/{family}").sample(pool, count):
            chosen.append({"uuid": r["uuid"], "family": family,
                           "sub_domain": r["sub_domain"],
                           "source_dataset": r["source_dataset"],
                           "messages": r["messages"]})
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=80)
    parser.add_argument("--counts", default="",
                        help="per-family counts, e.g. math:450,code:150,stem:400")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                        help="earlier part*.jsonl files whose prompts are skipped")
    parser.add_argument("--tag", default="part")
    parser.add_argument("--with-first", action="store_true",
                        help="prepend the first set (seed 0, 80 per family)")
    parser.add_argument("--part", default="0/1", help="i/n: every n-th prompt from i")
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    index, count = map(int, args.part.split("/"))
    exclude = {json.loads(x)["uuid"] for f in args.exclude
               for x in f.read_text().splitlines() if x.strip()}
    per_family = ({k: int(v) for k, v in (c.split(":") for c in args.counts.split(","))}
                  if args.counts else args.per_family)
    base = []
    if args.with_first:
        # Also (re)generate the first set (seed 0, 80 per family) in the same run.
        base = [{**p, "batch": "first"} for p in select_prompts(80, 0)]
        exclude |= {p["uuid"] for p in base}
    prompts = (base + select_prompts(per_family, args.seed, exclude))[index::count]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(prompts)} prompts for part {args.part}", flush=True)
    if args.dry_run:
        for p in prompts[:3]:
            print(p["family"], p["sub_domain"], p["messages"][-1]["content"][:120])
        return 0

    import vllm  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = snapshot_download(TARGET, revision=TARGET_REV)
    llm = vllm.LLM(model=path, tokenizer=path, dtype="bfloat16", seed=args.seed,
                   max_model_len=args.max_model_len,
                   gpu_memory_utilization=args.gpu_memory_utilization)
    tokenizer = llm.get_tokenizer()
    params = vllm.SamplingParams(temperature=0.6, top_p=0.95, top_k=20,
                                 max_tokens=args.max_tokens, seed=args.seed)
    # Render to text, then encode: tokenize=True returns a BatchEncoding in
    # recent transformers, not a list of ids.
    encoded = [tokenizer.encode(tokenizer.apply_chat_template(
        p["messages"], add_generation_prompt=True, enable_thinking=True,
        tokenize=False), add_special_tokens=False) for p in prompts]
    if not all(isinstance(i, int) for ids in encoded for i in ids):
        raise TypeError("prompt encoding did not produce token ids")
    started = time.perf_counter()
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in encoded], params)
    seconds = time.perf_counter() - started
    target = args.out / f"{args.tag}{index}of{count}.jsonl"
    with target.open("w") as handle:
        for prompt, ids, out in zip(prompts, encoded, outputs, strict=True):
            response = list(out.outputs[0].token_ids)
            handle.write(json.dumps({
                **{k: prompt[k] for k in ("uuid", "family", "sub_domain",
                                          "source_dataset")},
                "batch": prompt.get("batch", args.tag),
                "input_ids": list(ids) + response,
                "loss_mask": [0] * len(ids) + [1] * len(response),
                "prompt_length": len(ids),
                "response_length": len(response),
                "finish_reason": out.outputs[0].finish_reason,
            }) + "\n")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=False).stdout.strip()
    (args.out / f"{args.tag}{index}of{count}.provenance.json").write_text(json.dumps({
        "argv": sys.argv, "git_sha": sha or None, "vllm": vllm.__version__,
        "target": TARGET, "target_revision": TARGET_REV, "source": SOURCE,
        "skipped_rows_per_category": USED_PER_CATEGORY,
        "excluded_prompts": len(exclude), "seed": args.seed, "counts": per_family,
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                     "max_tokens": args.max_tokens, "seed": args.seed, "thinking": True},
        "max_model_len": args.max_model_len, "seconds": seconds,
        "prompts": len(prompts),
        "generated_tokens": sum(len(o.outputs[0].token_ids) for o in outputs),
    }, indent=1))
    print(f"wrote {target} in {seconds:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
