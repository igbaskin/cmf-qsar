#!/bin/bash
# Build the WSL environment of plan item ND13 (FlowMol3): Python 3.10, PyTorch 2.2.0 with CUDA 12.1,
# the CUDA build of DGL 2.0.0, and the libraries of cmfqsar.  Run it from the repository root in WSL:
#
#     bash benchmarks/flowmol_env.sh
#
# The environment is ~/micromamba/envs/flowmol (about 6 GB).  The CUDA build of DGL comes from the
# conda channel dglteam, because the host that pip uses for it (data.dgl.ai) could not be reached
# from the machine of the item.  The versions are those that were run; the packages that only
# FlowMol3 imports for its own analysis (wandb, posebusters, useful-rdkit-utils) are installed but
# never started (WANDB_MODE=disabled).
set -e
export MAMBA_ROOT_PREFIX=$HOME/micromamba
MM=$HOME/bin/micromamba
$MM create -y -n flowmol -c conda-forge python=3.10 pip
PIP="$HOME/micromamba/envs/flowmol/bin/python -m pip"
$PIP install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu121
$PIP install "numpy<2" scipy pandas einops pytorch-lightning==2.1.3 torch-ema pyyaml tqdm rdkit \
    "setuptools<81" torchdata==0.7.1 pydantic wandb==0.16.2 posebusters==0.4.4 \
    useful-rdkit-utils==0.3.12 "protobuf<5" joblib "scikit-learn>=1.3" scikit-image numba
$PIP install torch-scatter -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
$MM install -y -n flowmol -c dglteam/label/cu121 -c conda-forge "dgl=2.0.0=py310_0" networkx
echo "done; test with: WANDB_MODE=disabled ~/micromamba/envs/flowmol/bin/python -c 'from cmfqsar import flowgen; print(flowgen.available())'"
