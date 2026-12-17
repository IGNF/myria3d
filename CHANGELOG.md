# CHANGELOG

## Not yet released
- Conda environment: remove anaconda channel

## 3.10.0
- Add config to handle 100 m x 100 m patches

- Add Focal and Lovasz Losses and config

- Add preprocessing steps during hdf5 creation as they do not change at batch selection level (for example,GridSampling will always select the same points as it is deterministic)

- Add config parameters to set model size, i.e a larger model for a larger dataset

- Check that las/laz output can be read by pdal when running prediction.

- Clean mamba build to reduce Docker image size (14.6GB to 9.2GB)

### 3.9.1
- Remove usage of self-hosted runner and adapt tests accordingly:
  - predict-for-lidar-prod-optimization github workflow is disabled
  - Docker image is now hosted on ghcr.io
  - a release is auto-generated on pushing a tag, with functional tests output as assets

## 3.9.0
- Update environment:
  - match pdal==2.10
  - ign-pdal-tools :  match v1.16.0 + add missing dependency
- Add missing tests

- Fix lidar_hd_pre_transform to support missing RGB channels #138 (contrib from @CEZERT)

- Add a github action workflow to run a trained model on the lidar-prod thresholds optimisation dataset
(in order to automate thresholds optimization)

- new model weights: Deploy model trained on Fractal dataset (cf. https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet)

### 3.8.4
- fix: move IoU appropriately to fix wrong device error created by a breaking change in torch when using DDP.

### 3.8.3
- fix: prepare_data_per_node is a flag and was incorrectly used as a replacement for prepare_data.

### 3.8.2
- fix: points not dropped case in subsampling when the subtile contains only one point
- fix: type error in edge case when dropping points in DropPointsByClass (when there is only one remaining point)

### 3.8.1
- fix: propagate input las format to output las (in particular epsg which comes either from input or config)

## 3.8.0
- dev: log confusion matrices to Comet after each epoch.
- fix: do not mix the two way to log IoUs to avoid known lightning [Common Pitfalls](https://lightning.ai/docs/torchmetrics/stable/pages/lightning.html#common-pitfalls).

### 3.7.1
- fix: edge case when saving predictions under Classification channel, without saving entropy.

## 3.7.0
- Update all versions of Pytorch, Pytorch Lightning, and Pytorch Geometric.
  Changes are retrocompatible for models trained with older versions (with adjustment to the configuration file).
- Refactor logging of single-class IoUs to go from num_classes+1 torchmetrics instances to only 1.

### 3.6.1
- Set urllib3<2 for comet logging to function and add back seaborn for plotting optimal LR graph.

## 3.6.0
- Remove the "EPSG:2154" by default and use the metadata of the lidar file, unless a parameter is given.

### 3.5.2
- Track ./tests/data/ dir including single-point-cloud.laz.

### 3.5.1
- Run CICD operations for all branches prefixed with "staging-".

## 3.5.0
- Abandon of option to get circular patches since it was never used.

### 3.4.12
- Remove COPC datasets and dataloaders since they were abandonned and never used.

### 3.4.11
- Unification of max length of lines (99) by applying black everywhere.

### 3.4.10
- Migrate from setup.cfg to pyproject.toml and .flake8.

### 3.4.9
- Support edge-case where source LAZ has no valid subtile (i.e. pre_filter=False for all candidate subtiles) during hdf5 creation

### 3.4.8
- Raise an informative error in case of unexpected task_name

### 3.4.7
- Remove tqdm when splitting a lidar tile to avoid cluttered logs during data preparation

### 3.4.6
- Document the possible use of ign-pdal-tools for colorization

### 3.4.5
- Set a default task_name (fit) to avoid common error at lauch time

### 3.4.4
- Remove duplicated experiment configuration

### 3.4.3
- Remove outdated and incorrect hydra parameter in config.yaml

### 3.4.2
- Reconstruct absolute path of input LAS files explicitely, removing a costly glob operation

### 3.4.1
- Fix dataset description for pacasam: there was an unwanted int-to-int mapping in classification_dict

## 3.4.0
- Allow inference for the smallest possible patches (num_nodes=1) to have consistent inference behavior
