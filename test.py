import argparse
import json
import logging
import os
import random
import time
from argparse import RawTextHelpFormatter
from os.path import join

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as nnf
from monai.transforms import Resize, ScaleIntensityRangePercentiles

from layers.center_of_mass import CenterOfMassAligner
from trikeymorph import TriKeyMorph
from utils.logger import logging_args, setup_logger


def main():
    device = torch.device(config["device"])

    # Get data and config dict.
    with open(args.data_pairs_json, "r") as jf:
        data_pair_dicts = json.load(jf)

    # Build model.
    logger.info("Building model.")
    model = TriKeyMorph(**config["net"]["params"])
    model.to(device)
    logger.info(f"Loading model weight from {config['checkpoint']} ...")
    checkpoint = torch.load(
        config["checkpoint"], map_location=device, weights_only=False
    )
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=True)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)
    model.eval()

    if config["use_com"]:
        init_center = CenterOfMassAligner(
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )
        init_center.eval()
        init_center.to(device)
    else:
        init_center = None

    # Registration.
    in_shape = config["net"]["params"]["in_shape"]
    resize_transform = Resize(spatial_size=in_shape, mode="trilinear")
    scale_intensity = ScaleIntensityRangePercentiles(
        lower=1, upper=99, b_min=0.0, b_max=1.0
    )
    warped_dicts = []
    for data_pair_dict in data_pair_dicts:
        if data_pair_dict["set"] == "train":
            continue

        fixed_id = data_pair_dict["fixed_id"]
        moving_id = data_pair_dict["moving_id"]

        ## Preprocessing images.
        fixed_img_nib = nib.load(data_pair_dict["fixed_image"])
        moving_img_nib = nib.load(data_pair_dict["moving_image"])
        moving_seg_nib = nib.load(data_pair_dict["moving_segment"])

        fixed_img_nib = nib.as_closest_canonical(fixed_img_nib)
        moving_img_nib = nib.as_closest_canonical(moving_img_nib)
        moving_seg_nib = nib.as_closest_canonical(moving_seg_nib)

        fixed_header, fixed_affine = fixed_img_nib.header, fixed_img_nib.affine
        fixed_img = fixed_img_nib.get_fdata()[None, None, ...]
        moving_img = moving_img_nib.get_fdata()[None, None, ...]
        moving_seg = moving_seg_nib.get_fdata()[None, None, ...]
        fixed_img = torch.from_numpy(fixed_img).float().to(device)
        moving_img = torch.from_numpy(moving_img).float().to(device)
        moving_seg = torch.from_numpy(moving_seg).float().to(device)

        with torch.no_grad():
            start_t = time.perf_counter()
            if init_center is not None:
                com_moving_img, com_affine_mat = init_center(fixed_img, moving_img)
            else:
                com_affine_mat = torch.eye(3).view(1, 3, 3).to(device)
                com_moving_img = moving_img
            # inv_com_affine_mat = torch.inverse(com_affine_mat)

            fixed_img_half = resize_transform(fixed_img.squeeze(0))
            com_moving_img_half = resize_transform(com_moving_img.squeeze(0))
            fixed_img_half = scale_intensity(fixed_img_half)
            com_moving_img_half = scale_intensity(com_moving_img_half)
            fixed_img_half = fixed_img_half.unsqueeze(0)
            com_moving_img_half = com_moving_img_half.unsqueeze(0)

            _, _, _, _, _, _, level_affine_mats = model(
                fixed_img_half, com_moving_img_half
            )
            end_t = time.perf_counter()

            affine_mat = torch.bmm(level_affine_mats[-1], com_affine_mat)
            inv_affine_mat = torch.linalg.pinv(affine_mat)
            orig_shape = moving_img.shape
            grid = nnf.affine_grid(
                inv_affine_mat[:, :-1, :],
                orig_shape,
                align_corners=True,
            )
            warped_img = nnf.grid_sample(
                moving_img,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            warped_seg = nnf.grid_sample(
                moving_seg,
                grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            )

            warped_img_np = warped_img.cpu().numpy().copy()[0, 0, ...]
            warped_seg_np = warped_seg.cpu().numpy().copy()[0, 0, ...]

        # Writing results.
        warped_img_file = join(args.out_dir, f"{moving_id}.nii.gz")
        warped_seg_file = join(args.out_dir, f"{moving_id}.seg.nii.gz")

        warped_img = nib.nifti1.Nifti1Image(
            warped_img_np, affine=fixed_affine, header=fixed_header
        )
        warped_seg = nib.nifti1.Nifti1Image(
            warped_seg_np.astype(np.uint8), affine=fixed_affine, header=fixed_header
        )

        nib.save(warped_img, warped_img_file)
        nib.save(warped_seg, warped_seg_file)

        data_pair_dict["warped_image"] = warped_img_file
        data_pair_dict["warped_segment"] = warped_seg_file
        data_pair_dict["time"] = end_t - start_t
        warped_dicts.append(data_pair_dict)

        logger.info(f"Finished ProKeyMorph Test: {moving_id} -> {fixed_id}")

    # Saving result json.
    with open(join(args.out_dir, "warped.json"), "w") as jf:
        json.dump(warped_dicts, jf)

    logger.info(f"saved result file: {join(args.out_dir, 'warped.json')}")


if __name__ == "__main__":
    # Parse arguments.
    parser = argparse.ArgumentParser(
        formatter_class=RawTextHelpFormatter,
        description="Test ProKeyMorph.",
    )
    parser.add_argument(
        "--data_pairs_json",
        type=str,
        required=True,
        default="experiments/template/test/test_pairs.json",
        help="The data json file.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        default="/path/to/test/out",
        help="The output directory.",
    )
    parser.add_argument(
        "--test_config",
        type=str,
        required=True,
        default="experiments/template/test/test_config.json",
        help="Config file path.",
    )
    args = parser.parse_args()

    logging_args(args)

    # Loading config file.
    with open(args.test_config, "r") as jf:
        config = json.load(jf)

    # Fixing the random seed.
    if config["random_seed"] is not None:
        os.environ["PYTHONHASHSEED"] = str(config["random_seed"])
        random.seed(config["random_seed"])
        np.random.seed(config["random_seed"])
        torch.manual_seed(config["random_seed"])
        torch.cuda.manual_seed(config["random_seed"])
        torch.cuda.manual_seed_all(config["random_seed"])
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        # set_determinism(seed=config['random_seed'])

    # Setting up the logger.
    logger = setup_logger(
        "Test ProKeyMorph",
        clevel=logging.INFO,
        log_file=join(args.out_dir, "register.log"),
    )

    main()
