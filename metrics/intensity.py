import numpy as np
from skimage.metrics import structural_similarity


def compute_mse(predicted, target):
    mse = np.mean((predicted - target) ** 2)
    return mse.item()


def compute_psnr(predicted, target, max_pixel_value=1):
    mse = compute_mse(predicted, target)
    psnr = 10 * np.log10((max_pixel_value**2) / (mse + 1e-8))
    return psnr.item()


def compute_ssim(predicted, target):
    ssim = structural_similarity(predicted, target, data_range=1)
    return ssim.item()


def compute_ncc(predicted, target):
    predicted = predicted.flatten().astype(np.float32)
    target = target.flatten().astype(np.float32)

    predicted_n = predicted - np.mean(predicted)
    target_n = target - np.mean(target)

    num = np.sum(predicted_n * target_n)

    den = np.sqrt(np.sum(predicted_n**2) * np.sum(target_n**2))

    ncc = (num / den).item() if den != 0 else 0.0

    return ncc


def compute_nmi(predicted, target, bins=64):
    predicted_flat = predicted.reshape(-1)
    target_flat = target.reshape(-1)

    hist_2d, _, _ = np.histogram2d(predicted_flat, target_flat, bins=bins)

    eps = np.finfo(float).eps
    p_xy = hist_2d / (np.sum(hist_2d) + eps)

    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)

    p_xy_valid = p_xy[p_xy > 0]
    p_x_valid = p_x[p_x > 0]
    p_y_valid = p_y[p_y > 0]

    h_xy = -np.sum(p_xy_valid * np.log(p_xy_valid))
    h_x = -np.sum(p_x_valid * np.log(p_x_valid))
    h_y = -np.sum(p_y_valid * np.log(p_y_valid))

    nmi = (h_x + h_y) / (h_xy + eps)

    return nmi.item()


class MSEMetric:
    """MSE Metric."""

    def __init__(self):
        self.mse_list = []
        self.res_dict = {}

    def reset(self):
        self.mse_list.clear()
        self.res_dict.clear()

    def update(self, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
        mse = compute_mse(predicted, target)
        self.mse_list.append(mse)

    def result(self):
        self.res_dict = {
            "mse": np.array(self.mse_list).mean().item(),
        }

    def criteria(self):
        return {"criteria": self.res_dict["mse"]}


class PSNRMetric:
    """PSNR Metric."""

    def __init__(self):
        self.psnr_list = []
        self.res_dict = {}

    def reset(self):
        self.psnr_list.clear()
        self.res_dict.clear()

    def update(self, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
        psnr = compute_psnr(predicted, target)
        self.psnr_list.append(psnr)

    def result(self):
        self.res_dict = {
            "psnr": np.array(self.psnr_list).mean().item(),
        }

    def criteria(self):
        return {"criteria": self.res_dict["psnr"]}


class SSIMMetric:
    """SSIM Metric."""

    def __init__(self):
        self.ssim_list = []
        self.res_dict = {}

    def reset(self):
        self.ssim_list.clear()
        self.res_dict.clear()

    def update(self, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
        psnr = compute_ssim(predicted, target)
        self.ssim_list.append(psnr)

    def result(self):
        self.res_dict = {
            "ssim": np.array(self.ssim_list).mean().item(),
        }

    def criteria(self):
        return {"criteria": self.res_dict["ssim"]}


class NMIMetric:
    """NMI Metric."""

    def __init__(self):
        self.nmi_list = []
        self.res_dict = {}

    def reset(self):
        self.nmi_list.clear()
        self.res_dict.clear()

    def update(self, predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
        nmi = compute_nmi(predicted, target)
        self.nmi_list.append(nmi)

    def result(self):
        self.res_dict = {
            "nmi": np.array(self.nmi_list).mean().item(),
        }

    def criteria(self):
        return {"criteria": self.res_dict["nmi"]}
