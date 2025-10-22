import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import numpy as np
import matplotlib.pyplot as plt


def align_frequency(ref_wavelength, src_wavelength, src_intensities):
    f_ref = ref_wavelength.shape[0]
    f, ch = src_intensities.shape
    assert src_wavelength.shape[0] == f, f"{src_wavelength.shape[0]} != {src_intensities.shape[0]}"
    # assert src_intensities.shape[0] == f, src_intensities.shape
    from scipy.interpolate import interp1d
    src_intens_func = interp1d(src_wavelength, src_intensities.T, kind='linear')
    mask = np.logical_and(ref_wavelength >= src_wavelength.min(), ref_wavelength <= src_wavelength.max())
    src_intensities_interp = np.zeros((ch, f_ref))
    # linearly interpolate for the range that is covered by the src_wavelength.
    src_intensities_interp[:, mask] = src_intens_func(ref_wavelength[mask])
    # set the rest to zero.
    src_intensities_interp[:, ~mask] = 0
    assert src_intensities_interp.T.shape == (f_ref, ch)
    return src_intensities_interp.T  # [f_ref,3]


def eval_dot_mse(intensities, gt_intensities):
    # TODO: rename it's not dot anymore
    assert intensities.shape[1] == gt_intensities.shape[1] == 3
    normalized_est = intensities / np.linalg.norm(intensities)
    normalized_gt = gt_intensities / np.linalg.norm(gt_intensities)
    rmse = np.mean(np.mean((normalized_est - normalized_gt) ** 2, axis=0) ** 0.5)
    re = np.mean(np.mean((normalized_est - normalized_gt) ** 2, axis=0) ** 0.5 / np.max(normalized_gt, axis=0))
    assert np.mean((normalized_est - normalized_gt) ** 2, axis=0).shape == (3,)
    return rmse, re


def save_eval(data, output_path):
    dot, mse = data
    import csv
    with open(output_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mean_rmse", "re"])
        writer.writerow([f"$\\num{{{dot:.2E}}}~/~\\num{{{mse:.2E}}}$"])
