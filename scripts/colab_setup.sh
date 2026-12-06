#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/project
tar xzf /content/repo.tar.gz -C /content/project
cd /content/project
pip uninstall -y torchao || true
pip install -q vllm peft datasets math-verify pyyaml matplotlib pytest
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, vllm, peft, math_verify; print('torch:', torch.__version__, 'vllm:', vllm.__version__, 'peft:', peft.__version__)"
