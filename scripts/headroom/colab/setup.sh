#!/usr/bin/env bash
# One-time VM setup: unpack the uploaded repo snapshot, install it with vLLM,
# and pre-download the pinned models. Idempotent; writes /content/.setup_done.
set -euo pipefail
[ -f /content/.setup_done ] && exit 0
set -a; source /root/.secrets.env; set +a
mkdir -p /content/repo
tar -xzf /content/repo.tar.gz -C /content/repo
cd /content/repo
python -m pip install -q -e ./hs_connectors
python -m pip install -q -e '.[generator]' 'vllm==0.31.0'
python - <<'PY'
import torch, vllm
from huggingface_hub import snapshot_download
print("torch", torch.__version__, torch.cuda.get_device_name(0), "vllm", vllm.__version__)
snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
snapshot_download("RedHatAI/Qwen3-8B-speculator.eagle3",
                  revision="08610ffa01dd9f16731fe8f627b85905b6aa51c4")
PY
touch /content/.setup_done
