#!/usr/bin/env bash
# Shared environment for the 12-shard TokenDrop validation.
OLD=/home/jovyan/shares/SR008.nfs2/users/echerepanov/interns/gvolovikov
REPO=$OLD/tokendrop-mmm/repo
CKPT=$OLD/tokendrop-mmm/out/checkpoints/fetch_tokendrop_paper/mmm-tokendrop-001/79999
BASE=$OLD/.cache/openpi/openpi-assets/checkpoints/pi05_base/params
DATA=$OLD/datasets/MIKASA-Robo-MMM
PY_POLICY=$OLD/tokendrop-mmm/venv/bin/python
PY_SIM=$OLD/ManiSkill/.venv/bin/python
export OPENPI_DATA_HOME=$OLD/.cache/openpi
export MS_ASSET_DIR=$OLD/.maniskill
export MS_SKIP_ASSET_DOWNLOAD_PROMPT=1
export PYTHONPATH=$REPO/third_party/robomme/src
export MME_SERVE_MEMORY_MAX_STEPS=8192
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
