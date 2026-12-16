#!/bin/bash
set -euo pipefail
T=${PORTSAR_SCRATCH:?set PORTSAR_SCRATCH to a scratch directory}
mkdir -p $T/bin $T/mamba $T/logs $T/code $T/data $T/ckpt
cd $T
if [ ! -x $T/bin/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C $T bin/micromamba
fi
export MAMBA_ROOT_PREFIX=$T/mamba
export PIP_CACHE_DIR=$T/pipcache
export XDG_CACHE_HOME=$T/cache
$T/bin/micromamba create -y -n ps -c conda-forge python=3.11 gdal rasterio geopandas shapely pyproj rioxarray xarray zarr pandas polars duckdb pyarrow numpy scipy scikit-learn pystac-client planetary-computer s3fs tqdm matplotlib opencv pip
$T/bin/micromamba run -n ps pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
$T/bin/micromamba run -n ps pip install --no-cache-dir timm albumentations hydra-core omegaconf pytorch-toolbox segmentation-models-pytorch ultralytics
$T/bin/micromamba run -n ps python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.device_count())"
$T/bin/micromamba env export -n ps > $T/environment.lock.yml
echo SETUP_DONE
