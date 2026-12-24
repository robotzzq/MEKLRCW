from typing import Dict

import numpy as np

from metrics.anatomy import DiceMetric
from metrics.intensity import MSEMetric, NMIMetric, PSNRMetric, SSIMMetric


class RegisterMetric:
    """Registration Metric."""

    def __init__(
        self,
        use_mse: bool = True,
        use_psnr: bool = True,
        use_ssim: bool = True,
        use_nmi: bool = False,
        use_dice: bool = False,
        label_dict: Dict = None,
    ):
        assert use_mse or use_psnr or use_ssim or use_dice, (
            "At least one metric should be used."
        )
        if use_mse:
            self.mse_metric = MSEMetric()
        else:
            self.mse_metric = None
        if use_psnr:
            self.psnr_metric = PSNRMetric()
        else:
            self.psnr_metric = None
        if use_ssim:
            self.ssim_metric = SSIMMetric()
        else:
            self.ssim_metric = None
        if use_nmi:
            self.nmi_metric = NMIMetric()
        else:
            self.nmi_metric = None
        if use_dice:
            self.dice_metric = DiceMetric(label_dict)
        else:
            self.dice_metric = None

        self.res_dict = {}

    def reset(self):
        if self.mse_metric is not None:
            self.mse_metric.reset()
        if self.psnr_metric is not None:
            self.psnr_metric.reset()
        if self.ssim_metric is not None:
            self.ssim_metric.reset()
        if self.nmi_metric is not None:
            self.nmi_metric.reset()
        if self.dice_metric is not None:
            self.dice_metric.reset()

    def update(
        self,
        predicted_img: np.ndarray,
        target_img: np.ndarray,
        predicted_seg: np.ndarray = None,
        target_seg: np.ndarray = None,
    ) -> np.ndarray:
        if self.mse_metric is not None:
            self.mse_metric.update(predicted_img, target_img)
        if self.psnr_metric is not None:
            self.psnr_metric.update(predicted_img, target_img)
        if self.ssim_metric is not None:
            self.ssim_metric.update(predicted_img, target_img)
        if self.nmi_metric is not None:
            self.nmi_metric.update(predicted_seg, target_seg)
        if self.dice_metric is not None:
            assert predicted_seg is not None and target_seg is not None, (
                "predicted_seg and target_seg should be provided when use_dice is True."
            )
            self.dice_metric.update(predicted_seg, target_seg)

    def result(self):
        if self.psnr_metric is not None:
            self.psnr_metric.result()
            self.res_dict.update(self.psnr_metric.res_dict)
        if self.ssim_metric is not None:
            self.ssim_metric.result()
            self.res_dict.update(self.ssim_metric.res_dict)
        if self.nmi_metric is not None:
            self.nmi_metric.result()
            self.res_dict.update(self.nmi_metric.res_dict)
        if self.dice_metric is not None:
            self.dice_metric.result()
            self.res_dict.update(self.dice_metric.res_dict)

    def criteria(self):
        score = 0
        if "mse" in self.res_dict.keys():
            score -= self.res_dict["mse"]
        if "psnr" in self.res_dict.keys():
            score += self.res_dict["psnr"]
        if "ssim" in self.res_dict.keys():
            score += self.res_dict["ssim"]
        if "nmi" in self.res_dict.keys():
            score += self.res_dict["nmi"]
        if "Total-dsc" in self.res_dict.keys():
            score += 100 * self.res_dict["Total-dsc"]

        return {"criteria": score}
