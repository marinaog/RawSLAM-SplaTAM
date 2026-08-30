"""
Render an already-trained run (a directory with config.py + params.npz, e.g.
under experiments/rawslam/<run_name>) from its final checkpoint and compute
rendering-quality metrics against the ground-truth frames: psnr, psnr_raw,
psnr_mu, ssim, depth_l1.

This is a post-hoc, read-only evaluation: it never re-trains anything, it
just replays the dataset through the frozen Gaussians. Results are cached to
`posthoc_render_metrics.json` (summary) and `posthoc_render_metrics_per_frame.json`
(per-frame rows) inside the run directory so repeated invocations (e.g. from
evaluate_raw_logexp_all_scenes.py) don't need to re-render.

Usage:
    python scripts_eval/evaluate_rendering.py experiments/rawslam/kitchen_raw_logexp
    python scripts_eval/evaluate_rendering.py experiments/rawslam/kitchen_raw_logexp --stride 5
"""
import argparse
import json
import math
import os
import sys
from importlib.machinery import SourceFileLoader

import numpy as np
import torch
from tqdm import tqdm

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASE_DIR)

from scripts.eval_only import get_dataset  # noqa: E402
from datasets.gradslam_datasets import load_dataset_config  # noqa: E402
from utils.recon_helpers import setup_camera  # noqa: E402
from utils.slam_external import calc_psnr  # noqa: E402
from utils.slam_helpers import (  # noqa: E402
    transform_to_frame, transformed_params2rendervar, transformed_params2depthplussilhouette,
)
from utils.eval_helpers import raw2normal  # noqa: E402
from diff_gaussian_rasterization import GaussianRasterizer as Renderer  # noqa: E402
from pytorch_msssim import ms_ssim  # noqa: E402

METRIC_KEYS = ["mean_psnr", "mean_psnr_raw", "mean_psnr_mu", "mean_ssim", "depth_l1"]
CACHE_FILENAME = "posthoc_render_metrics.json"
PER_FRAME_FILENAME = "posthoc_render_metrics_per_frame.json"


def psnr_mu(img1, img2, mu=5000.0):
    """mu-law PSNR (Kalantari & Ramamoorthi 2017), mu=5000 by default.

    Applies T(x) = log1p(mu * x) / log1p(mu) to [0, 1] linear HDR tensors
    before computing PSNR, so errors in bright regions are compressed the
    same way the human eye perceives them.
    """
    denom = math.log1p(mu)
    t1 = torch.log1p(mu * img1.clamp(min=0)) / denom
    t2 = torch.log1p(mu * img2.clamp(min=0)) / denom
    mse_val = ((t1 - t2) ** 2).mean()
    return -10 * torch.log10(mse_val)


def is_run_dir(path):
    """True if `path` is a trained run directory: has config.py and a params checkpoint."""
    if not os.path.isdir(path):
        return False
    if not os.path.exists(os.path.join(path, "config.py")):
        return False
    if os.path.exists(os.path.join(path, "params.npz")):
        return True
    return any(
        f.startswith("params") and f.endswith(".npz") and f != "params.npz"
        for f in os.listdir(path)
    )


def _find_params_path(run_dir):
    params_path = os.path.join(run_dir, "params.npz")
    if os.path.exists(params_path):
        return params_path
    checkpoints = sorted(
        [f for f in os.listdir(run_dir) if f.startswith("params") and f.endswith(".npz") and f != "params.npz"],
        key=lambda f: int(f[len("params"):-len(".npz")]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No params.npz or checkpoint found in {run_dir}")
    return os.path.join(run_dir, checkpoints[-1])


def evaluate_run(run_dir, device="cuda:0", stride=1):
    """Render every `stride`-th frame of `run_dir` and compute quality metrics.

    Returns (summary, rows): `summary` is a dict of mean metrics (+ metadata),
    `rows` is a list of per-frame metric dicts.
    """
    config_path = os.path.join(run_dir, "config.py")
    experiment = SourceFileLoader(os.path.basename(config_path), config_path).load_module()
    config = experiment.config

    device_t = torch.device(device)
    raw = config.get("raw", False)
    use_mlp = config.get("use_mlp", False)

    dataset_config = config["data"]
    if "gradslam_data_cfg" not in dataset_config:
        gradslam_data_cfg = {"dataset_name": dataset_config["dataset_name"]}
    else:
        gradslam_data_cfg = load_dataset_config(dataset_config["gradslam_data_cfg"])

    dataset_config.setdefault("ignore_bad", False)
    dataset_config.setdefault("use_train_split", True)

    dataset = get_dataset(
        config_dict=gradslam_data_cfg,
        basedir=dataset_config["basedir"],
        sequence=os.path.basename(dataset_config["sequence"]),
        start=dataset_config["start"],
        end=dataset_config["end"],
        stride=dataset_config["stride"],
        desired_height=dataset_config["desired_image_height"],
        desired_width=dataset_config["desired_image_width"],
        device=device_t,
        relative_pose=True,
        ignore_bad=dataset_config["ignore_bad"],
        use_train_split=dataset_config["use_train_split"],
        raw=raw,
    )
    num_frames = dataset_config["num_frames"]
    if num_frames == -1:
        num_frames = len(dataset)

    params_path = _find_params_path(run_dir)
    params = dict(np.load(params_path, allow_pickle=True))
    params = {k: torch.tensor(params[k]).to(device_t).float() for k in params.keys()}

    variables = {}
    mlp_path = os.path.join(run_dir, "mlp.pt")
    if use_mlp and os.path.exists(mlp_path):
        from utils.slam_helpers import TinyColorMLP
        variables["color_mlp"] = TinyColorMLP().to(device_t)
        variables["color_mlp"].load_state_dict(torch.load(mlp_path, map_location=device_t))

    sil_thres = config["mapping"]["sil_thres"]
    mapping_iters = config["mapping"]["num_iters"]
    add_new_gaussians = config["mapping"]["add_new_gaussians"]

    rows = []
    cam = None
    first_frame_w2c = None
    with torch.no_grad():
        pbar = tqdm(range(num_frames), desc=os.path.basename(run_dir.rstrip("/")))
        for time_idx in pbar:
            color, depth, intrinsics, pose = dataset[time_idx]
            intrinsics = intrinsics[:3, :3]
            color = color.permute(2, 0, 1) / (65535 if raw else 255)
            depth = depth.permute(2, 0, 1)

            if time_idx == 0:
                first_frame_w2c = torch.linalg.inv(pose)
                alpha_threshold = 1.0 / 65535.0 if raw else 1.0 / 255.0
                cam = setup_camera(
                    color.shape[2], color.shape[1], intrinsics.cpu().numpy(),
                    first_frame_w2c.detach().cpu().numpy(), alpha_threshold=alpha_threshold,
                )

            if time_idx != 0 and (time_idx % stride) != 0:
                continue

            curr_data = {
                "cam": cam, "im": color, "depth": depth, "id": time_idx,
                "intrinsics": intrinsics, "w2c": first_frame_w2c,
            }

            transformed_gaussians = transform_to_frame(
                params, time_idx, gaussians_grad=False, camera_grad=False,
            )
            rendervar = transformed_params2rendervar(
                params, transformed_gaussians, variables=variables if variables else None,
            )
            depth_sil_rendervar = transformed_params2depthplussilhouette(
                params, curr_data["w2c"], transformed_gaussians,
            )

            depth_sil, _, _ = Renderer(raster_settings=curr_data["cam"])(**depth_sil_rendervar)
            rastered_depth = depth_sil[0, :, :].unsqueeze(0)
            valid_depth_mask = (curr_data["depth"] > 0)
            rastered_depth = rastered_depth * valid_depth_mask
            silhouette = depth_sil[1, :, :]
            presence_sil_mask = (silhouette > sil_thres)

            im, _, _ = Renderer(raster_settings=curr_data["cam"])(**rendervar)
            if mapping_iters == 0 and not add_new_gaussians:
                weighted_im = im * presence_sil_mask * valid_depth_mask
                weighted_gt_im = curr_data["im"] * presence_sil_mask * valid_depth_mask
            else:
                weighted_im = im * valid_depth_mask
                weighted_gt_im = curr_data["im"] * valid_depth_mask

            psnr_raw_val = calc_psnr(weighted_im, weighted_gt_im).mean()
            psnr_mu_val = psnr_mu(weighted_im, weighted_gt_im)

            if raw:
                bright_factor = 0.98 / (torch.quantile(weighted_gt_im, 0.99) + 1e-6)
                ldr_im = raw2normal(weighted_im, is_torch=True, bright_factor=bright_factor)
                ldr_gt = raw2normal(weighted_gt_im, is_torch=True, bright_factor=bright_factor)
                psnr_val = calc_psnr(ldr_im, ldr_gt).mean()
                ssim_val = ms_ssim(
                    ldr_im.unsqueeze(0).cpu(), ldr_gt.unsqueeze(0).cpu(), data_range=1.0, size_average=True,
                )
            else:
                psnr_val = psnr_raw_val
                ssim_val = ms_ssim(
                    weighted_im.unsqueeze(0).cpu(), weighted_gt_im.unsqueeze(0).cpu(), data_range=1.0, size_average=True,
                )

            if mapping_iters == 0 and not add_new_gaussians:
                diff_depth_l1 = torch.abs((rastered_depth - curr_data["depth"]) * presence_sil_mask)
            else:
                diff_depth_l1 = torch.abs(rastered_depth - curr_data["depth"])
            diff_depth_l1 = diff_depth_l1 * valid_depth_mask
            depth_l1_val = (diff_depth_l1.sum() / valid_depth_mask.sum()).item()

            rows.append({
                "frame": time_idx,
                "psnr": float(psnr_val),
                "psnr_raw": float(psnr_raw_val),
                "psnr_mu": float(psnr_mu_val),
                "ssim": float(ssim_val),
                "depth_l1": depth_l1_val,
            })
            pbar.set_postfix({
                "psnr": f"{np.mean([r['psnr'] for r in rows]):.2f}",
                "psnr_mu": f"{np.mean([r['psnr_mu'] for r in rows]):.2f}",
            })

    def mean_key(k):
        vals = [r[k] for r in rows if r.get(k) is not None and not math.isnan(r[k])]
        return float(np.mean(vals)) if vals else None

    summary = {
        "run_dir": os.path.relpath(run_dir),
        "params_path": os.path.relpath(params_path),
        "stride": stride,
        "num_frames_evaluated": len(rows),
        "mean_psnr": mean_key("psnr"),
        "mean_psnr_raw": mean_key("psnr_raw"),
        "mean_psnr_mu": mean_key("psnr_mu"),
        "mean_ssim": mean_key("ssim"),
        "depth_l1": mean_key("depth_l1"),
    }
    return summary, rows


def save_results(run_dir, summary, rows):
    cache_path = os.path.join(run_dir, CACHE_FILENAME)
    with open(cache_path, "w") as f:
        json.dump(summary, f, indent=2)
    per_frame_path = os.path.join(run_dir, PER_FRAME_FILENAME)
    with open(per_frame_path, "w") as f:
        json.dump(rows, f, indent=2)
    return cache_path


def main():
    parser = argparse.ArgumentParser(
        description="Render a trained run from its checkpoint and report mean rendering-quality metrics.",
    )
    parser.add_argument("run_dir", type=str, help="Path to a run directory (must contain config.py and params.npz)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth keyframe.")
    args = parser.parse_args()

    if not is_run_dir(args.run_dir):
        print(f"{args.run_dir} does not look like a run directory (missing config.py / params).")
        sys.exit(1)

    summary, rows = evaluate_run(args.run_dir, device=args.device, stride=args.stride)
    save_results(args.run_dir, summary, rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
