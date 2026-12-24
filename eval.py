import argparse
import json
import os
import random
import sys
from argparse import RawTextHelpFormatter
from functools import partial
from multiprocessing import Pool
from os.path import join

import nibabel as nib
import numpy as np
from openpyxl import Workbook

sys.path.append(os.getcwd())
from metrics import (
    compute_dice_fast_multiclass,
    compute_dist_multiclass,
    compute_mse,
    compute_ncc,
    compute_nmi,
    compute_ssim,
)
from utils.logger import logging_args, setup_logger


def eval_registration(data_dict):
    fixed_id, moving_id = data_dict["fixed_id"], data_dict["moving_id"]
    data_set = data_dict["set"]

    logger.info(f"Start evaluating {moving_id} -> {fixed_id}")
    res_dict = {
        "FIXED_ID": fixed_id,
        "MOVING_ID": moving_id,
        "SET": data_set,
    }

    # Compute intensity results.
    fixed_img_nib = nib.load(data_dict["fixed_image"])
    warped_img_nib = nib.load(data_dict["warped_image"])
    fixed_img_nib = nib.as_closest_canonical(fixed_img_nib)
    warped_img_nib = nib.as_closest_canonical(warped_img_nib)

    fixed_img = fixed_img_nib.get_fdata()
    fixed_img_min, fixed_img_max = fixed_img.min(), fixed_img.max()
    fixed_img -= fixed_img_min
    fixed_img /= fixed_img_max - fixed_img_min

    warped_img = warped_img_nib.get_fdata()
    warped_img_min, warped_img_max = warped_img.min(), warped_img.max()
    warped_img -= warped_img_min
    warped_img /= warped_img_max - warped_img_min

    if args.mse:
        res_dict["MSE"] = compute_mse(warped_img, fixed_img)

    if args.ssim:
        res_dict["SSIM"] = compute_ssim(warped_img, fixed_img)

    if args.ncc:
        res_dict["NCC"] = compute_ncc(warped_img, fixed_img)

    if args.nmi:
        res_dict["NMI"] = compute_nmi(warped_img, fixed_img, bins=64)

    del fixed_img, warped_img
    logger.info(f"Finished intensity evaluation {moving_id} -> {fixed_id}")

    # Compute anatomy results.
    fixed_seg_nib = nib.load(data_dict["fixed_segment"])
    warped_seg_nib = nib.load(data_dict["warped_segment"])
    fixed_seg_nib = nib.as_closest_canonical(fixed_seg_nib)
    warped_seg_nib = nib.as_closest_canonical(warped_seg_nib)

    fixed_seg = fixed_seg_nib.get_fdata().astype(np.int32)
    warped_seg = warped_seg_nib.get_fdata().astype(np.int32)
    max_label = max(np.max(arr) for arr in [fixed_seg, warped_seg])
    assert num_classes >= max_label, (
        f"{moving_id}->{fixed_id}",
        f"The maximum label {max_label} not matching num classes {num_classes}!",
    )

    ## compute DSC
    if args.dsc:
        label_list = list(range(num_classes + 1))
        warped_dsc = compute_dice_fast_multiclass(warped_seg, fixed_seg, label_list)

        warped_dsc_dict = {}
        for i in range(1, num_classes + 1):
            warped_dsc_dict[anatomy_dict[str(i)]] = warped_dsc[i]

        res_dict["DSC"] = np.mean(warped_dsc[1:]).item()
        res_dict["DSC-DICT"] = warped_dsc_dict

    ## compute Distance
    if args.dist:
        warped_hd, warped_hd95, warped_assd = compute_dist_multiclass(
            warped_seg, fixed_seg, 1
        )

        warped_hd_dict, warped_hd95_dict, warped_assd_dict = {}, {}, {}
        for i in range(1, num_classes + 1):
            warped_hd_dict[anatomy_dict[str(i)]] = warped_hd[i - 1]
            warped_hd95_dict[anatomy_dict[str(i)]] = warped_hd95[i - 1]
            warped_assd_dict[anatomy_dict[str(i)]] = warped_assd[i - 1]

        res_dict["HD"] = np.mean(warped_hd).item()
        res_dict["HD95"] = np.mean(warped_hd95).item()
        res_dict["ASSD"] = np.mean(warped_assd).item()
        res_dict["HD-DICT"] = warped_hd_dict
        res_dict["HD95-DICT"] = warped_hd95_dict
        res_dict["ASSD-DICT"] = warped_assd_dict

    logger.info(f"Finished anatomy evaluation {moving_id} -> {fixed_id}")

    del fixed_seg, warped_seg

    res_dict["TIME"] = data_dict["time"]
    logger.info(f"Finished evaluating {moving_id} -> {fixed_id}")

    return res_dict


def eval_registration_partial(index, warped_dicts):
    return eval_registration(warped_dicts[index])


def main():
    # Evaluating.
    p = Pool(args.num_pools)
    partial_work = partial(eval_registration_partial, warped_dicts=warped_dicts)
    index_iter = range(len(warped_dicts))
    res_dicts = p.map(partial_work, index_iter)

    # Writing result json.
    with open(join(args.result_json), "w") as jf:
        json.dump(res_dicts, jf)

    # Writing result xlsx.
    wb = Workbook()
    wb.create_sheet(index=0, title="results")
    ws = wb.active

    _res_dict = res_dicts[0]
    xlsx_items = [item for item in _res_dict if "DICT" not in item]
    ws.append(xlsx_items)

    data_result_list = []
    for res_dict in res_dicts:
        xlsx_row = []
        for key, val in res_dict.items():
            if "DICT" in key:
                continue
            xlsx_row.append(val)
        ws.append(xlsx_row)
        data_result_list.append(np.array(xlsx_row[3:]))  # Exclude ID and SET

    wb.save(args.result_xlsx)

    # Displaying results.
    data_results = np.vstack(data_result_list)
    data_results_mean = data_results.mean(axis=0)
    for i, key in enumerate(xlsx_items[3:]):  # Exclude ID and SET
        logger.info(f"AVG {key}: {data_results_mean[i]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=RawTextHelpFormatter,
        description="Evaluate Registration.",
    )
    parser.add_argument(
        "--no_mse",
        action="store_false",
        dest="mse",
        help="Disable MSE evaluation.",
    )
    parser.add_argument(
        "--no_ssim",
        action="store_false",
        dest="ssim",
        help="Disable SSIM evaluation.",
    )
    parser.add_argument(
        "--no_ncc",
        action="store_false",
        dest="ncc",
        help="Normalized Cross-correlation evaluation.",
    )
    parser.add_argument(
        "--no_nmi",
        action="store_false",
        dest="nmi",
        help="Disable NMI evaluation.",
    )
    parser.add_argument(
        "--no_dsc",
        action="store_false",
        dest="dsc",
        help="Disable DSC evaluation.",
    )
    parser.add_argument(
        "--no_dist",
        action="store_false",
        dest="dist",
        help="Disable Distance evaluation.",
    )
    parser.add_argument(
        "--anatomy_json",
        type=str,
        required=True,
        default="experiments/template/test/anatomy_4.json",
        help="The anatomy json file.",
    )
    parser.add_argument(
        "--data_json",
        type=str,
        required=True,
        default="/path/to/test/out/warped.json",
        help="The data json file.",
    )
    parser.add_argument(
        "--result_json",
        type=str,
        required=True,
        default="/path/to/result/out/result.json",
        help="The result warped json file.",
    )
    parser.add_argument(
        "--result_xlsx",
        type=str,
        required=True,
        default="/path/to/result/out/warped/result.xlsx",
        help="The result xlsx file.",
    )
    parser.add_argument(
        "--seed",
        default=123,
        type=int,
        help="The random seed.",
    )
    parser.add_argument(
        "--num_pools",
        default=4,
        type=int,
        help="Number of multiprocess pools.",
    )
    args = parser.parse_args()
    logging_args(args)
    logger = setup_logger("Registration Evaluation.")

    # Fixing random seed.
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Loading the anatomy json file.
    with open(args.anatomy_json, "r") as jf:
        anatomy_dict = json.load(jf)
    num_classes = len(anatomy_dict)

    # Loading the warped json.
    with open(args.data_json, "r") as jf:
        warped_dicts = json.load(jf)

    main()
