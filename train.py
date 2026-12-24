import argparse
import logging
import os
import time
from argparse import RawTextHelpFormatter
from os.path import join
from pathlib import Path

import json5
import numpy as np
import swanlab
import torch
import torch.nn.functional as nnf
from monai.data import DataLoader, Dataset, NibabelReader
from monai.transforms import (
    Compose,
    EnsureTyped,
    LoadImaged,
    RandAdjustContrastd,
    RandBiasFieldd,
    RandGaussianNoised,
    Resized,
    ScaleIntensityRangePercentilesd,
)
from torch import amp

from layers.center_of_mass import CenterOfMassAligner
from losses.register import RegisterLoss
from losses.regularization import EnergyRegularLoss
from metrics import onehot_torch
from metrics.metrics_factory import get_metric
from spatial_transform.affine_torch import random_affine_augment
from trikeymorph import TriKeyMorph
from utils import get_instance
from utils.data import (
    parse_rotate_param,
    parse_scale_param,
    parse_shear_param,
    parse_translate_param,
    reset_data,
)
from utils.logger import logging_args, setup_logger
from utils.random import fix_random_seed
from utils.training import optimizer_to

torch.multiprocessing.set_sharing_strategy("file_system")


def validate(
    data_loader,
    init_center,
    model,
    metric,
    device,
):
    # Setting.
    device = torch.device(device)

    if init_center is not None:
        init_center.eval()
        init_center.to(device)

    model.to(device)
    model.eval()
    metric.reset()

    with torch.no_grad():
        for i, sample in enumerate(data_loader):
            # load data
            fixed_img = sample["fixed_image"].to(device)
            moving_img = sample["moving_image"].to(device)
            fixed_seg = sample["fixed_segment"].to(device)
            moving_seg = sample["moving_segment"].to(device)

            # predict
            if init_center is not None:
                moving_img, com_affine_mat = init_center(fixed_img, moving_img)
            else:
                com_affine_mat = torch.eye(4).view(1, 4, 4).to(device)
            _, _, _, _, _, _, level_affine_mats = model(fixed_img, moving_img)
            affine_mat = torch.bmm(level_affine_mats[-1], com_affine_mat)
            inv_affine_mat = torch.linalg.pinv(affine_mat)
            in_shape = moving_img.shape
            grid = nnf.affine_grid(
                inv_affine_mat[:, :-1, :],
                in_shape,
                align_corners=True,
            )
            warped_img = nnf.grid_sample(
                moving_img,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )

            fixed_img_np = np.squeeze(fixed_img.cpu().numpy(), axis=(0, 1))
            warped_img_np = np.squeeze(warped_img.cpu().numpy(), axis=(0, 1))
            if metric.dice_metric is not None:
                fixed_seg = torch.squeeze(fixed_seg, dim=(0, 1)).int()
                fixed_seg_np = fixed_seg.cpu().numpy()
                warped_seg = nnf.grid_sample(
                    moving_seg,
                    grid,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=True,
                )
                warped_seg = torch.squeeze(warped_seg, dim=(0, 1)).int()
                warped_seg_np = warped_seg.cpu().numpy()
            else:
                fixed_seg_np = None
                warped_seg_np = None

            metric.update(warped_img_np, fixed_img_np, fixed_seg_np, warped_seg_np)

        # Clean memory.
        del (
            sample,
            fixed_img,
            moving_img,
            fixed_seg,
            moving_seg,
            com_affine_mat,
            level_affine_mats,
            affine_mat,
            inv_affine_mat,
            grid,
            warped_img,
            warped_seg,
        )
        torch.cuda.empty_cache()

    # Compute average loss and metric.
    metric.result()
    val_info = {}
    val_info.update(metric.res_dict)
    val_info.update(metric.criteria())

    return val_info


def train_one_epoch(
    epoch,
    train_loader,
    scale_augment,
    init_center,
    model,
    register_loss,
    energy_loss,
    loss_weights,
    optimizer,
    lr_scheduler,
    solver,
):
    # Setting.
    device = torch.device(solver["device"])
    log_interval = solver["log_interval"]

    optimizer_to(optimizer, device)
    if config["solver"]["use_amp"]:
        scaler = amp.GradScaler()

    # Training.
    if init_center is not None:
        init_center.eval()
        init_center.to(device)

    model = model.to(device)
    model.train()
    lr_update_epochs = config["solver"]["lr_update_epochs"]
    epoch_loss, epoch_register_loss, epoch_energy_loss = 0, 0, 0
    for i, sample in enumerate(train_loader):
        # pre-processing
        fixed_img = sample["fixed_image"].to(device)
        moving_img = sample["moving_image"].to(device)
        fixed_seg = sample["fixed_segment"].to(device)
        moving_seg = sample["moving_segment"].to(device)

        with torch.no_grad():
            # augmentation
            aug_moving_img, aug_affine_mat = random_affine_augment(
                images=moving_img,
                thetas=config["train_data"]["thetas"],
                translates=config["train_data"]["translates"],
                scales=config["train_data"]["scales"],
                shears=config["train_data"]["shears"],
                scale_params=scale_augment,
                return_affine_matrix=True,
            )

            if init_center is not None:
                aug_moving_img, com_affine_mat = init_center(fixed_img, aug_moving_img)
            else:
                com_affine_mat = torch.eye(4).view(1, 4, 4).to(device)
            init_affine_mat = torch.bmm(com_affine_mat, aug_affine_mat)

        # forward
        with amp.autocast(
            device_type="cuda",
            enabled=config["solver"]["use_amp"],
            dtype=torch.bfloat16,
        ):
            (
                level_x_feats,
                level_y_feats,
                level_x_means,
                level_y_means,
                level_x_vars,
                level_y_vars,
                level_affine_mats,
            ) = model(fixed_img, aug_moving_img)

        # compute losses
        iter_loss, iter_register_loss, iter_spatial_loss, iter_energy_loss = 0, 0, 0, 0
        for l in range(len(level_affine_mats)):
            x_feat = level_x_feats[l]
            y_feat = level_y_feats[l]
            x_mean = level_x_means[l]
            y_mean = level_y_means[l]
            x_var = level_x_vars[l]
            y_var = level_y_vars[l]
            affine_mat = level_affine_mats[l]

            ## register loss
            register_level_weight = loss_weights["register"]["levels"][l]
            if affine_mat is not None:
                accum_affine_mat = torch.bmm(affine_mat, init_affine_mat)
                inv_accum_affine_mat = torch.linalg.pinv(accum_affine_mat)
                grid = nnf.affine_grid(
                    inv_accum_affine_mat[:, :-1, :],
                    moving_img.shape,
                    align_corners=False,
                )
                warped_img = nnf.grid_sample(
                    moving_img,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                warped_seg = nnf.grid_sample(
                    moving_seg,
                    grid,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=False,
                )
                warped_seg = torch.squeeze(warped_seg, 1).long()
                warped_seg_onehot = onehot_torch(warped_seg, num_reg_classes).float()
                iter_register_level_loss = register_loss(
                    warped_img, fixed_img, warped_seg_onehot, fixed_seg
                )
                iter_register_loss += register_level_weight * iter_register_level_loss

            ## energy loss
            if energy_loss is not None:
                energy_level_weight = loss_weights["energy"]["levels"][l]
                if (x_feat is not None) and (y_feat is not None):
                    iter_energy_loss_level = energy_loss(x_feat, y_feat)
                    iter_energy_loss += energy_level_weight * iter_energy_loss_level

        iter_register_loss *= loss_weights["register"]["total"]
        iter_loss += iter_register_loss
        if energy_loss is not None:
            iter_energy_loss *= loss_weights["energy"]["total"]
            iter_loss += iter_energy_loss

        if config["solver"]["use_amp"]:
            scaler.scale(iter_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            iter_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        epoch_loss += iter_loss.detach().cpu().item()
        epoch_register_loss += iter_register_loss.detach().cpu().item()
        if energy_loss is not None:
            epoch_energy_loss += iter_energy_loss.detach().cpu().item()

        # logging
        if i % log_interval == 0:
            mem = torch.cuda.max_memory_allocated() / (1024.0**3)
            logger_info = (
                f"Epoch[{epoch:04d}] Iter[{i:04d}]: "
                f"Total-loss: {iter_loss.detach().cpu().item():.2f}, "
                f"Register: {iter_register_loss.detach().cpu().item():.2f}, "
            )
            if energy_loss is not None:
                logger_info += f"Energy: {iter_energy_loss.detach().cpu().item():.2f}, "

            logger_info += (
                f"lr: {optimizer.param_groups[0]['lr']:.6f}, max mem: {mem:.2f} GB."
            )
            logger.info(logger_info)

        # clean memory
        del (
            sample,
            fixed_img,
            moving_img,
            fixed_seg,
            moving_seg,
            aug_moving_img,
            aug_affine_mat,
            com_affine_mat,
            init_affine_mat,
            level_x_feats,
            level_y_feats,
            level_x_means,
            level_y_means,
            level_x_vars,
            level_y_vars,
            level_affine_mats,
            x_feat,
            y_feat,
            x_mean,
            y_mean,
            x_var,
            y_var,
            affine_mat,
            accum_affine_mat,
            inv_accum_affine_mat,
            grid,
            warped_img,
            warped_seg,
            warped_seg_onehot,
            iter_loss,
            iter_register_loss,
            iter_spatial_loss,
            iter_energy_loss,
        )
        torch.cuda.empty_cache()

    # Update learning rate.
    if lr_scheduler is not None and epoch >= lr_update_epochs:
        lr_scheduler.step()

    # Compute average loss and metric.
    train_info = {
        "total-loss": epoch_loss / (i + 1),
        "register-loss": epoch_register_loss / (i + 1),
        "energy-loss": epoch_energy_loss / (i + 1),
    }

    return train_info


def train(
    train_fixed_data,
    train_moving_data,
    val_fixed_data,
    val_moving_data,
    init_center,
    model,
    register_loss,
    energy_loss,
    loss_weights,
    metric,
    optimizer,
    lr_scheduler,
    solver,
):
    # Resumes checkpoint or starts a new training.
    if solver["resume"]["checkpoint"] is not None:
        logger.info(f"Loading checkpoint from {solver['resume']['checkpoint']}.")
        checkpoint = torch.load(
            solver["resume"]["checkpoint"], weights_only=False, map_location="cpu"
        )

        epoch_start = checkpoint["current"]["epoch"] + 1
        best = checkpoint["best"]
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info("Resuming model info: ")
        print(json5.dumps(checkpoint["current"], indent=4))
        run = swanlab.init(
            project="train-registration",
            experiment_name=config["name"],
            config=args.train_config,
            logdir=join(solver["save_dir"], "logs"),
            mode="offline",
        )
    else:
        epoch_start = 0
        best = {
            "epoch": 0,
            "train": {"reg-loss": np.inf, "mat-reg": np.inf},
            "val": {"criteria": -np.inf},
        }
        for _v in config["metric"]["params"]["label_dict"].values():
            best["val"][_v] = 0.0

        # Initialize SwanLab for monitoring.
        run = swanlab.init(
            project="train-registration",
            experiment_name=config["name"],
            config=args.train_config,
            logdir=join(solver["save_dir"], "logs"),
            mode="offline",
        )

    # Training data
    train_data = reset_data(train_fixed_data, train_moving_data, shuffle=True)
    train_dataset = Dataset(
        data=train_data,
        transform=Compose(
            [
                LoadImaged(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    reader=NibabelReader(
                        as_closest_canonical=True,
                        squeeze_non_spatial_dims=True,
                    ),
                    image_only=True,
                    ensure_channel_first=True,
                ),
                Resized(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    spatial_size=in_shape,
                    size_mode="all",
                    mode=["trilinear", "trilinear", "nearest", "nearest"],
                ),
                ScaleIntensityRangePercentilesd(
                    keys=["fixed_image", "moving_image"],
                    lower=1.0,
                    upper=99.0,
                    b_min=0.0,
                    b_max=1.0,
                ),
                RandAdjustContrastd(
                    keys=["fixed_image", "moving_image"],
                    gamma=(0.7, 1.5),
                    prob=0.5,
                ),
                RandGaussianNoised(
                    keys=["fixed_image", "moving_image"],
                    prob=0.5,
                    mean=0.0,
                    std=0.1,
                ),
                RandBiasFieldd(
                    keys=["fixed_image", "moving_image"],
                    degree=3,
                    coeff_range=(0.0, 0.1),
                    prob=0.5,
                ),
                EnsureTyped(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    track_meta=False,
                ),
            ]
        ),
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        shuffle=True,
        batch_size=config["train_data"]["batch_size"],
        num_workers=config["train_data"]["num_workers"],
    )
    logger.info(f"Training data size: {len(train_data)}.")

    # Validation data.
    val_data = reset_data(val_fixed_data, val_moving_data, shuffle=False)
    val_dataset = Dataset(
        data=val_data,
        transform=Compose(
            [
                LoadImaged(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    reader=NibabelReader(
                        as_closest_canonical=True,
                        squeeze_non_spatial_dims=True,
                    ),
                    image_only=False,
                    ensure_channel_first=True,
                ),
                Resized(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    spatial_size=in_shape,
                    size_mode="all",
                    mode=["trilinear", "trilinear", "nearest", "nearest"],
                ),
                ScaleIntensityRangePercentilesd(
                    keys=["fixed_image", "moving_image"],
                    lower=1.0,
                    upper=99.0,
                    b_min=0.0,
                    b_max=1.0,
                ),
                EnsureTyped(
                    keys=[
                        "fixed_image",
                        "moving_image",
                        "fixed_segment",
                        "moving_segment",
                    ],
                    track_meta=False,
                ),
            ]
        ),
    )
    logger.info(f"Validation data size: {len(val_data)}.")
    val_loader = DataLoader(
        dataset=val_dataset,
        shuffle=False,
        batch_size=1,
        num_workers=0,
    )

    # Epoch training.
    warmup_epochs = config["solver"]["warmup_epochs"]
    affine_slope = config["solver"]["affine_slope"]
    epoch_end = warmup_epochs + solver["num_epochs"]
    time_start = time.time()
    for epoch in range(epoch_start, epoch_end):
        # Reset data
        if solver["reset_data_each_epoch"]:
            train_dataset.data = reset_data(
                train_fixed_data, train_moving_data, shuffle=True
            )
            train_loader = DataLoader(
                dataset=train_dataset,
                shuffle=True,
                batch_size=config["train_data"]["batch_size"],
                num_workers=config["train_data"]["num_workers"],
            )

        current = {"epoch": epoch, "train": {}, "val": {}}
        logger.info(f"Start training epoch {epoch:04}.")

        # Update augment.
        if epoch < warmup_epochs:
            scale_augment = 0
        else:
            scale_augment = np.clip((epoch + 1 - warmup_epochs) / affine_slope, None, 1)
        logger.info(f"Augmentation Scale: {scale_augment}.")

        # Trains one epoch.
        current["train"] = train_one_epoch(
            epoch,
            train_loader,
            scale_augment,
            init_center,
            model,
            register_loss,
            energy_loss,
            loss_weights,
            optimizer,
            lr_scheduler,
            solver,
        )
        logger.info("Training results:")
        logger.info(json5.dumps(current["train"], indent=2))
        try:
            for k in current["train"]:
                run.log({f"train-{k}": current["train"][k]}, step=epoch)
            run.log({"learning-rate": optimizer.param_groups[0]["lr"]}, step=epoch)
        except RuntimeError as e:
            logger.error(f"Error logging training results to SwanLab: {e}")

        # Evaluates the model on the validation samples.
        if epoch % config["solver"]["val_interval"] == 0:
            logger.info("Start evaluating.")
            current["val"] = validate(
                val_loader,
                init_center,
                model,
                metric,
                solver["device"],
            )
            logger.info("Evaluation results:")
            logger.info(json5.dumps(current["val"], indent=4))
            for k in current["val"]:
                run.log({f"val-{k}": current["val"][k]}, step=epoch)
        else:
            current["val"]["criteria"] = -np.inf

        # Removes the redundant checkpoint.
        prefix = os.path.join(solver["save_dir"], solver["prefix"])
        save_last_n_epochs = solver["save_last_n_epochs"]
        if epoch > save_last_n_epochs - 1:
            remove_ckpt = f"{prefix}-{(epoch - save_last_n_epochs):04d}.ckpt"
            if os.path.exists(remove_ckpt):
                os.remove(remove_ckpt)

        # Saves the checkpoint.
        model.cpu()
        checkpoint = {
            "best": best,
            "current": current,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": lr_scheduler.state_dict(),
        }
        torch.save(checkpoint, f"{prefix}-{current['epoch']:04d}.ckpt")
        if (
            config["solver"]["save_best"]
            and "val" in current
            and current["val"]["criteria"] > best["val"]["criteria"]
        ):
            best.update(current)
            best_checkpoint = {
                "current": current,
                "state_dict": model.state_dict(),
            }
            torch.save(best_checkpoint, f"{prefix}-best.ckpt")

        # Logging info.
        logger.info(f"Best model at epoch {best['epoch']}.")

    # End of epoch.
    avg_epoch_time = (time.time() - time_start) / (epoch + 1)
    logger.info(f"Average cost time per epoch: {avg_epoch_time:.2f} s.")

    # Close SwanLab.
    run.finish()


def main():
    # Build training dataloader.
    logger.info("Building training dataloader.")
    with open(config["train_data"]["fixed_file"], "r") as f:
        train_fixed_data = json5.load(f)
    with open(config["train_data"]["moving_file"], "r") as f:
        train_moving_data = json5.load(f)

    # Build validation data.
    with open(config["val_data"]["fixed_file"], "r") as f:
        val_fixed_data = json5.load(f)
    with open(config["val_data"]["moving_file"], "r") as f:
        val_moving_data = json5.load(f)

    # Build model.
    logger.info("Building model.")
    model = TriKeyMorph(**config["net"]["params"])

    if config["solver"]["use_com"]:
        init_center = CenterOfMassAligner(
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )
    else:
        init_center = None

    if config["solver"]["pretrain"] is not None:
        logger.info(
            f"Loading pretrained checkpoint from {config['solver']['pretrain']}."
        )
        checkpoint = torch.load(
            config["solver"]["pretrain"], weights_only=False, map_location="cpu"
        )
        new_state_dict = {
            key.replace("_orig_mod.", ""): value
            for key, value in checkpoint["state_dict"].items()
            # if "keypoint" not in key
        }
        missing_keys, unexpected_keys = model.load_state_dict(
            new_state_dict, strict=False
        )
        logger.info("Missing keys when loading checkpoint: .")
        for missing_key in missing_keys:
            logger.info(f"{missing_key}")
        logger.info("Unexpected keys when loading checkpoint: .")
        for unexpected_key in unexpected_keys:
            logger.info(f"{unexpected_key}")

    # Build learning rate scheduler and optimizer.
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = get_instance(torch.optim, config["optimizer"], trainable_params)
    lr_scheduler = get_instance(
        torch.optim.lr_scheduler, config["lr_scheduler"], optimizer
    )

    # Build loss and metric.
    logger.info("Building loss and metric.")
    register_loss = RegisterLoss(**config["loss"]["params"])
    loss_weights = {"register": config["loss"]["weights"]}
    if "energy_regularization" in config:
        energy_loss = EnergyRegularLoss(**config["energy_regularization"]["params"])
        loss_weights["energy"] = config["energy_regularization"]["weights"]
    else:
        energy_loss = None

    metric = get_metric(config["metric"]["type"], **config["metric"]["params"])

    # Start to train.
    if config["solver"]["use_compile"]:
        compiled_model = torch.compile(model, backend="inductor")
        train(
            train_fixed_data,
            train_moving_data,
            val_fixed_data,
            val_moving_data,
            init_center,
            compiled_model,
            register_loss,
            energy_loss,
            loss_weights,
            metric,
            optimizer,
            lr_scheduler,
            config["solver"],
        )
    else:
        train(
            train_fixed_data,
            train_moving_data,
            val_fixed_data,
            val_moving_data,
            init_center,
            model,
            register_loss,
            energy_loss,
            loss_weights,
            metric,
            optimizer,
            lr_scheduler,
            config["solver"],
        )


if __name__ == "__main__":
    # Parse arguments.
    parser = argparse.ArgumentParser(
        formatter_class=RawTextHelpFormatter,
        description="ProKeyMorph Registration Training.",
    )
    parser.add_argument(
        "--train_config",
        required=True,
        type=str,
        default="experiments/template/train/train_config.json",
        help="The data directory.",
    )
    args = parser.parse_args()
    print(f"The config file is from: {args.train_config}.")
    logging_args(args)

    # Load configuration file.
    if args.train_config:
        with open(args.train_config, "r") as jf:
            config = json5.load(jf)
    else:
        raise AssertionError("Configuration file need to be specified.")

    in_shape = config["net"]["params"]["in_shape"]
    num_dims = len(in_shape)
    num_keypoints = config["net"]["params"]["num_keypoints"]
    num_reg_classes = len(config["metric"]["params"]["label_dict"])

    config["train_data"]["thetas"] = parse_rotate_param(
        config["train_data"]["theta_range"], num_dims
    )
    config["train_data"]["translates"] = parse_translate_param(
        config["train_data"]["translate_range"], num_dims
    )
    config["train_data"]["scales"] = parse_scale_param(
        config["train_data"]["scale_range"], num_dims
    )
    config["train_data"]["shears"] = parse_shear_param(
        config["train_data"]["shear_range"], num_dims
    )

    # Fix random seed.
    if config["random_seed"] is not None:
        fix_random_seed(config["random_seed"])

    # Setup logger.
    Path(join(config["solver"]["save_dir"], "logs")).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        config["name"],
        clevel=logging.INFO,
        log_file=join(
            config["solver"]["save_dir"], f"train-{config['solver']['prefix']}.log"
        ),
    )

    main()
