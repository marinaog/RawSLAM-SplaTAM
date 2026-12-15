<h1 align="center">RawSLAM: SplaTAM</h1>

<p align="center">
    <a href="https://scholar.google.com/citations?user=vg4rVmUAAAAJ&hl=es"><strong>Marina Orozco González</strong></a>
    ·
    <a href="https://scholar.google.es/citations?user=BNdMkI8AAAAJ&hl=es"><strong>Luis Merino</strong></a>
  </p>
  <p align="center"><a href="https://robotics.upo.es/">Service Robotics Lab</a> · Universidad Pablo de Olavide</p>

<h3 align="center">3DV 2027</h3>
<h3 align="center">
  <a href="https://arxiv.org/abs/2609.20589">Paper</a> |
  <a href="https://huggingface.co/datasets/marinaog00/RawSLAM">Dataset</a> |
  <a href="https://github.com/marinaog/RawSLAM">Main repository</a> |
  <a href="https://marinaog.github.io/RawSLAM/">Project Page</a>
</h3>

<p align="center">
This repository contains the version of <a href="https://github.com/spla-tam/SplaTAM">SplaTAM</a> used as a baseline in our paper <a href="https://arxiv.org/abs/2609.20589">RawSLAM: Online HDR Gaussian SLAM from Linear Radiance</a> (3DV'27).
It runs SplaTAM on the RawSLAM dataset, both on standard 8-bit LDR images and on 16-bit linear HDR images with our HDR module (log-space colours and bit-depth-aware rasterization).
</p>
<br>

> [!NOTE]
> This repository is one part of the RawSLAM project: it contains our adaptation of [SplaTAM](https://github.com/spla-tam/SplaTAM).
> Our method ([RawSLAM-MonoGS](https://github.com/marinaog/RawSLAM-MonoGS)), the other baselines and the code used to record the dataset
> are listed in the [main repository](https://github.com/marinaog/RawSLAM).

---

## 1. Clone the repository

```bash
git clone --recursive https://github.com/marinaog/RawSLAM-SplaTAM.git
cd RawSLAM-SplaTAM
```

Our HDR rasterizer, [RawSLAM-diff-gaussian-rasterization-w-depth](https://github.com/marinaog/RawSLAM-diff-gaussian-rasterization-w-depth),
is included as a git submodule, and both installation options below install it at the commit used in the paper.

## 2. Install

### With Docker (recommended)

Use the official SplaTAM Docker image with a virtual environment, as in the original repository:

```bash
docker pull nkeetha/splatam:v1
bash bash_scripts/start_docker.bash
```

`start_docker.bash` mounts the repository at `/SplaTAM` and names the container `splatam`. Inside the container:

```bash
cd /SplaTAM/
pip install virtualenv --user
mkdir venv
virtualenv --system-site-packages venv/splatam
source venv/splatam/bin/activate
pip install -r venv_requirements.txt
```

The next time, restart the same container with `docker start -ai splatam` and run `source /SplaTAM/venv/splatam/bin/activate`.

### With conda

```bash
conda create -n splatam python=3.10
conda activate splatam
conda install -c "nvidia/label/cuda-11.6.0" cuda-toolkit
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.6 -c pytorch -c conda-forge
pip install -r requirements.txt
```

## 3. Weights & Biases

The configurations log to [Weights & Biases](https://wandb.ai) (`use_wandb=True`). Either log in:

```bash
export WANDB_API_KEY=<your_key>
```

or log locally, without an account:

```bash
export WANDB_MODE=offline
```

## 4. Prepare the RawSLAM dataset

Download the dataset and extract the HDR and LDR images as described in
[RawSLAM-MonoGS](https://github.com/marinaog/RawSLAM-MonoGS#4-prepare-the-rawslam-dataset).
This gives one folder per scene with `raw_linear_sRGB/` (HDR), `sRGB/` (LDR), `depth/` and `groundtruth.txt`.

SplaTAM reads the scenes from `data/rawslam/<scene>/`. Link your extracted dataset there:

```bash
mkdir -p data
ln -s /path/to/datasets/rawslam data/rawslam
```

> **With Docker**, a link that points outside the repository is not visible inside the container.
> Instead, add `--volume="/path/to/datasets/rawslam:/SplaTAM/data/rawslam" \` to the `docker run` command in
> `bash_scripts/start_docker.bash` before starting the container.

## 5. Run

All runs use `scripts/splatam.py` with a configuration file from `configs/rawslam/`:

| Pipeline | Input | Config |
|---|---|---|
| SplaTAM | 8-bit LDR | `configs/rawslam/<scene>_srgb_l1.py` |
| SplaTAM + HDR module | 16-bit linear HDR | `configs/rawslam/<scene>_raw_logexp.py` |

where `<scene>` is one of `bottles`, `boxes`, `cabin`, `candles`, `christmas`, `coat_rack`, `coffee`, `kitchen`, `nerdy_robot` and `small_city`.

Example on the *bottles* scene:

```bash
python scripts/splatam.py configs/rawslam/bottles_srgb_l1.py      # LDR
python scripts/splatam.py configs/rawslam/bottles_raw_logexp.py   # HDR module
```

Results are written to `experiments/rawslam/<run_name>/`, where `<run_name>` is the name of the configuration
(e.g. `bottles_raw_logexp`). The tracking (ATE RMSE) and rendering metrics are computed at the end of the run.

### Rendering metrics on linear radiance

`scripts_eval/evaluate_rendering.py` renders a finished run again from its final checkpoint and computes PSNR,
PSNR on linear radiance, PSNR-μ, SSIM and depth L1:

```bash
python scripts_eval/evaluate_rendering.py experiments/rawslam/bottles_raw_logexp
```

The metrics are saved to `posthoc_render_metrics.json` inside the run folder.

## Citation

If you use this code or the dataset, please cite:

```bibtex
@inproceedings{orozco2027rawslam,
  title     = {{RawSLAM}: Online {HDR} Gaussian {SLAM} from Linear Radiance},
  author    = {Orozco Gonz{\'a}lez, Marina and Merino, Luis},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2027}
}
```

and the work this code is built on:

```bibtex
@inproceedings{keetha2024splatam,
  title     = {SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM},
  author    = {Keetha, Nikhil and Karhade, Jay and Jatavallabhula, Krishna Murthy and Yang, Gengshan and Scherer, Sebastian and Ramanan, Deva and Luiten, Jonathon},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2024}
}
```

## License

This code is derived from SplaTAM and is released under the same license, see [LICENSE](LICENSE).

---

The original README of SplaTAM can be found in the original repository: [spla-tam/SplaTAM](https://github.com/spla-tam/SplaTAM).
