import os
from src.loader.realworld_dataset import RealDiffractionDataset

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from matplotlib import pyplot as plt
import cv2
import scipy
import numpy as np

EPS = 1e-12

import numpy as np

"""
Alternating between pixel-to-wavelength mapping and everything else.
"""


class SensitivityEstimator:
    def __init__(self,
                 num_basis_ss=31,
                 num_basis_atten=3,
                 max_iter_icp=20,
                 num_pix2wave_weights=2,
                 fluorescent=False,
                 ):
        super(SensitivityEstimator, self).__init__()
        # Store configuration parameters only
        self.num_basis_ss = num_basis_ss
        self.num_basis_atten = num_basis_atten
        self.max_iter_icp = max_iter_icp
        self.num_pix2wave_weights = num_pix2wave_weights
        self.fluorescent = fluorescent

    def get_initial_pix2wave_params(self, image_flu_vec, image_flu_freq, top_k=2):
        assert image_flu_vec.shape[1] == image_flu_freq.shape[1], (
            image_flu_vec.shape, image_flu_freq.shape)
        peak_inds_image = []
        peak_inds_freq = []
        for ch in range(3):
            peak_inds_freq.append(np.argsort(image_flu_freq[:, ch].flatten())[::-1][:top_k])
            peak_inds_image.append(np.argsort(image_flu_vec[:, ch].flatten())[::-1][:top_k])
        peak_inds_image = np.hstack(peak_inds_image)
        peak_inds_freq = np.hstack(peak_inds_freq)
        A = np.vstack([
            peak_inds_image ** i for i in range(self.num_pix2wave_weights)[::-1]
        ]).T
        B = peak_inds_freq.astype(float)
        x = np.linalg.lstsq(A, B, rcond=None)[0]
        assert x.shape == (self.num_pix2wave_weights,), x.shape
        return x

    def pix2wave_mat(self, inds, pix2wave_map):
        assert inds.shape == (self.f,)
        assert pix2wave_map.shape == (self.F, 1)

        pind = np.ceil(pix2wave_map).astype(int)
        mind = np.floor(pix2wave_map).astype(int)
        pind = np.clip(pind, 0, self.f - 1)
        mind = np.clip(mind, 0, self.f - 1)
        kernel = np.zeros((self.F, self.f))
        for i in range(self.F):
            if pix2wave_map[i] < 0 or pix2wave_map[i] > self.f - 0.5:
                continue
            if pind[i] == mind[i]:
                kernel[i, pind[i]] = 1
            else:

                kernel[i, pind[i]] = pix2wave_map[i] - mind[i]
                kernel[i, mind[i]] = pind[i] - pix2wave_map[i]
        assert kernel.shape == (self.F, self.f)
        return kernel

    def get_initial_atten_weights(self, basis):
        """
        returns the parameter which corresponds to all one attenuation
        :return:
        """
        f, deg = basis.shape
        initial = np.linalg.lstsq(basis, np.ones(f), rcond=None)[0]
        assert initial.shape == (deg,), initial.shape
        return initial

    def get_fourier_basis(self, x, deg=1):
        """
        :param x: (f,) 1d vec.
        :param deg: int, odd-number
        :return: (f, deg)
        """
        assert deg % 2 == 1, f"deg must be odd number: {deg}"
        wave_l, wave_u = x.min(), x.max()
        width = wave_u - wave_l
        assert width > 0, f"Invalid range: {range}"
        angles = 2 * np.pi * (x - wave_l) / width
        sin = np.sin(angles[:, None] * np.arange(1, deg // 2 + 1)[None, :])
        cos = np.cos(angles[:, None] * np.arange(1, deg // 2 + 1)[None, :])
        first_comp = np.ones_like(x)
        basis = np.hstack([first_comp[:, None], sin, cos])
        assert basis.shape == (len(x), deg), basis.shape
        return basis

    def get_pix2wave_vec(self, pix2wave_weights, deg=None):
        if deg is None:
            deg = self.num_pix2wave_weights
        wave = np.vstack([
            self.rel_pixel_coord ** i for i in range(deg)[::-1]
        ]).T @ pix2wave_weights
        assert wave.shape == (self.F,), wave.shape
        return wave

    def prepare_inputs(self, F, f, L, gt_spec, gt_wavelength, initial_weights, spec_basis,
                       mask_light, interp_matrix, gt_atten_weights, gt_pix2wave_map_weights,
                       fluorescent_obs, fluorescent_illum, sensitivity_mean, output_dir):
        import datetime
        today = datetime.date.today()
        today_str = today.strftime("%y%m%d")
        # L=1 fixed, no need for mask_light processing
        self.camname = os.path.basename(output_dir)
        self.output_dir = os.path.join(output_dir, 'LED_Flu' if self.fluorescent else 'LED')
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"Output directory: {os.path.abspath(self.output_dir)}")

        self.rel_pixel_coord = np.arange(F)
        self.wavelength_inds = np.arange(f)
        self.F = F
        self.f = f
        self.L = 1  # Fixed to single light source

        self.interp_matrix = interp_matrix
        self.f_sens = self.interp_matrix.shape[1]
        spec_basis = spec_basis[..., :self.num_basis_ss]
        assert spec_basis.shape == (3, self.f_sens, self.num_basis_ss), spec_basis.shape
        if initial_weights is None:
            initial_weights = np.zeros((self.num_basis_ss, 3))
            initial_weights[0, :] = 1
        assert initial_weights.shape == (self.num_basis_ss, 3), initial_weights.shape
        initial_spec = np.vstack([spec_basis[i] @ initial_weights[:, i] for i in range(3)]).T
        initial_weights = initial_weights / initial_spec.max()
        self.initial_weights = initial_weights
        self.sensitivity_weights = initial_weights
        self.spec_basis = spec_basis
        self.atten_basis = self.get_fourier_basis(self.wavelength_inds, deg=self.num_basis_atten)
        assert self.atten_basis.shape == (f, self.num_basis_atten), self.atten_basis.shape

        self.sensitivity = np.vstack([self.spec_basis[i] @ self.sensitivity_weights[:, i] for i in range(3)]).T
        self.sensitivity_mean = sensitivity_mean

        self.gt_pix2wave_map_weights = gt_pix2wave_map_weights
        self.fluorescent_obs = fluorescent_obs
        self.fluorescent_illum = fluorescent_illum
        if not self.fluorescent:
            pix2wave_map_a_initial = f / F
            pix2wave_map_bias_initial = 0
            weights = np.zeros(self.num_pix2wave_weights)
            weights[-2:] = np.hstack([pix2wave_map_a_initial, pix2wave_map_bias_initial])
            self.pix2wave_map_weights = weights
            self.ini_pix2wave_map_weights = weights
        if gt_atten_weights is not None:
            if len(gt_atten_weights) < self.num_basis_atten:
                gt_atten_weights = np.hstack([gt_atten_weights, np.zeros(self.num_basis_atten - len(gt_atten_weights))])
            elif len(gt_atten_weights) > self.num_basis_atten:
                gt_atten_weights = gt_atten_weights[:self.num_basis_atten]
        self.gt_atten_weights = gt_atten_weights

        # L=1 fixed, single light source
        self.attenuation_weights = self.get_initial_atten_weights(self.atten_basis)
        self.atten_scale = self.get_atten_fulldim_vec(self.attenuation_weights)

        self.epoch = 0
        self.gt_spec = gt_spec
        self.gt_wavelength = gt_wavelength

    def estimate(self, illum, images, gt_spec=None, gt_wavelength=None, initial_weights=None,
                 spec_basis=None, mask_light=None, interp_matrix=None, gt_atten_weights=None,
                 gt_pix2wave_map_weights=None, fluorescent_obs=None, fluorescent_illum=None,
                 sensitivity_mean=None, output_dir=None):
        from tqdm.auto import tqdm
        # Get dimensions from data - L is fixed to 1
        f = illum.shape[0]
        F = images[1].shape[0]
        L = 1
        # Prepare inputs with data-dependent variables
        self.prepare_inputs(F=F, f=f, L=L, gt_spec=gt_spec, gt_wavelength=gt_wavelength,
                            initial_weights=initial_weights, spec_basis=spec_basis,
                            mask_light=mask_light, interp_matrix=interp_matrix,
                            gt_atten_weights=gt_atten_weights, gt_pix2wave_map_weights=gt_pix2wave_map_weights,
                            fluorescent_obs=fluorescent_obs, fluorescent_illum=fluorescent_illum,
                            sensitivity_mean=sensitivity_mean, output_dir=output_dir)

        self.estimate_pix2wave([illum[None, ...], [item[None, ...] for item in images]])
        self.estimate_sensitivity([illum[None, ...], [item[None, ...] for item in images]])
        self.save_results()

    def estimate_pix2wave(self, data):
        illum, images = data
        m_1_gt = images[1]
        m_0_gt = images[0]
        assert m_0_gt.shape[1:] == (3,), m_0_gt.shape  # (1, 3)
        assert m_1_gt.shape[1:] == (self.F, 3), m_1_gt.shape  # (1, F, 3)

        if self.fluorescent is False:
            result = self.estimate_kernel_icp(illum.squeeze(0), m_1_gt.squeeze(0))
            self.prev_pix2wave_map_weights = self.pix2wave_map_weights
            self.pix2wave_map_weights = result
            assert self.pix2wave_map_weights.shape == (self.num_pix2wave_weights,), self.pix2wave_map_weights.shape

            flu_pix2wave_map_weights = self.get_initial_pix2wave_params(self.fluorescent_obs, self.fluorescent_illum.T * (self.interp_matrix @ self.sensitivity_mean))
            assert flu_pix2wave_map_weights is not None, "flu_pix2wave_map_weights must be provided"
            self.flu_pix2wave_map_weights = flu_pix2wave_map_weights  # compute solely for evaluation

        elif self.fluorescent is True:
            flu_pix2wave_map_weights = self.get_initial_pix2wave_params(self.fluorescent_obs, self.fluorescent_illum.T * (self.interp_matrix @ self.sensitivity_mean))
            assert flu_pix2wave_map_weights is not None, "flu_pix2wave_map_weights must be provided"
            self.flu_pix2wave_map_weights = self.pix2wave_map_weights = flu_pix2wave_map_weights  # compute solely for evaluation

    def estimate_sensitivity(self, data):
        illum, images = data
        m_1_gt = images[1]
        m_0_gt = images[0]
        assert m_0_gt.shape[1:] == (3,), m_0_gt.shape  # (1, 3)
        assert m_1_gt.shape[1:] == (self.F, 3), m_1_gt.shape  # (1, F, 3)

        sensitivity_weights, light_scale, attenuation_weights = self.estimate_sensitivity_core(illum,
                                                                                               m_0_gt,
                                                                                               m_1_gt,
                                                                                               )
        self.sensitivity_weights = sensitivity_weights
        self.attenuation_weights = attenuation_weights

        assert self.attenuation_weights.shape == (self.num_basis_atten,), self.attenuation_weights.shape

        self.sensitivity = np.vstack([self.spec_basis[i] @ self.sensitivity_weights[:, i] for i in range(3)]).T
        self.ratio_m0_to_m1 = 1.
        self.atten_scale = self.get_atten_fulldim_vec(self.attenuation_weights)
        assert self.sensitivity.shape == (self.f_sens, 3), self.sensitivity.shape

    def save_results(self):
        res = {
            "pix2wave_map_weights": self.pix2wave_map_weights,
            "sensitivity": self.sensitivity,
            "wavelength": self.gt_wavelength
        }
        plt.close()

        if hasattr(self, "ini_pix2wave_map_weights"):
            ini_pix2wave = self.get_pix2wave_vec(self.ini_pix2wave_map_weights)
        else:
            ini_pix2wave = None
        est_pix2wave = self.get_pix2wave_vec(self.pix2wave_map_weights)
        gt_pix2wave = None
        if self.flu_pix2wave_map_weights is not None:
            ref_pix2wave = self.get_pix2wave_vec(self.flu_pix2wave_map_weights, deg=len(self.flu_pix2wave_map_weights))
        else:
            ref_pix2wave = None

        if self.flu_pix2wave_map_weights is not None:
            plt.plot(np.arange(self.F),
                     est_pix2wave,
                     linestyle='--', c="black")
            if ini_pix2wave is not None:
                plt.plot(np.arange(self.F),
                         ini_pix2wave,
                         linestyle="--", c="black", alpha=0.3)
            if gt_pix2wave is not None:
                plt.plot(np.arange(self.F),
                         gt_pix2wave,
                         c="r")
            if ref_pix2wave is not None:
                plt.plot(np.arange(self.F),
                         ref_pix2wave,
                         c="orange")

            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)

            plt.ylim(-10, self.f + 10)
            plt.savefig(os.path.join(self.output_dir, "pix2wave_map_eval.png"), transparent=True,
                        bbox_inches='tight',
                        dpi=1000,
                        pad_inches=0,
                        )
            plt.close()

        fig = plt.figure()
        sensitivity = self.interp_matrix @ self.sensitivity
        mask = np.logical_and(self.gt_wavelength >= 400 * 1e-9, self.gt_wavelength <= 700 * 1e-9)
        for ch in range(3):
            if self.gt_spec is not None:
                plt.plot(self.gt_wavelength[mask], self.gt_spec.T[ch][mask], color=["r", "g", "b"][ch], linestyle="--")
            plt.plot(self.gt_wavelength[mask],
                     sensitivity[:, ch][mask] / sensitivity[mask].max(),
                     color=["r", "g", "b"][ch],
                     )
            plt.axis("off")
        plt.ylim(0, 1.1)

        fig.canvas.draw()
        plot_image = fig.canvas.renderer._renderer

        output_path = os.path.join(self.output_dir, f"{self.camname}_ours.png")
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, transparent=True, dpi=1000)
        plt.close()

        from src.utils import io_utils

        pinv_interp = np.linalg.pinv(self.interp_matrix)
        data = io_utils.eval_dot_mse(self.sensitivity, pinv_interp @ self.gt_spec)
        print(f"Estimation Done! Relative Error : {data[1]:.2E}")
        print("*" * 30)

        io_utils.save_eval(data, os.path.join(self.output_dir, f"{self.camname}_ss_acc.txt"))

    def get_atten_mat(self, atten_weights):
        atten_scale = self.get_atten_fulldim_vec(atten_weights)
        atten_scale = np.clip(atten_scale, 0, None)
        scale_mat = np.diag((atten_scale.flatten() + EPS))
        return atten_scale, scale_mat

    def get_atten_fulldim_vec(self, atten_weights):  # this is reciprocal of attenuation
        atten_scale = self.atten_basis @ atten_weights  # [f,deg] @ [deg] -> [f]
        assert atten_scale.shape == (self.f,), atten_scale.shape
        return 1 / (atten_scale + EPS)

    def estimate_kernel_icp(self, illum, m_1_gt):
        assert m_1_gt.shape == (self.F, 3), m_1_gt.shape
        assert illum.shape == (self.f,), illum.shape

        _, original_to_scaled = self.get_atten_mat(self.attenuation_weights)
        sensitivity = self.interp_matrix @ self.sensitivity_mean
        sensitivity_scaled = original_to_scaled @ sensitivity

        vec_a_light = [(illum * sensitivity_scaled[:, ch]).flatten()
                       for ch in range(3)]
        vec_a = np.array(vec_a_light) / np.max(vec_a_light, axis=1, keepdims=True)
        vec_m = np.array([m_1_gt[:, ch] / m_1_gt[:, ch].max() for ch in range(3)])

        src = vec_m  # [3, F]
        tar = vec_a  # [3, f]
        np.savez(os.path.join(self.output_dir, f"pixel_to_wave_data.npz"),
                 src=src,
                 tar=tar,
                 gt_affine_param=self.gt_pix2wave_map_weights)
        src = self.get_homogeneous_vec(src)
        tar = self.get_homogeneous_vec(tar)
        x = self.solve_icp_2Dsets(src, tar, verbose=True, n_iter=self.max_iter_icp, tol=1e-20,
                                  dim=self.num_pix2wave_weights)
        return x

    def solve_icp_2Dsets(self, src_points, tar_points, verbose=False, n_iter=10, tol=1e-8, dim=2):
        assert src_points.ndim == tar_points.ndim == 3, f"{src_points.shape} and {tar_points.shape} is imcompatible"
        from tqdm.auto import tqdm
        from scipy.spatial import KDTree

        num_vec_pairs, F, _ = src_points.shape
        num_vec_pairs, f, _ = tar_points.shape

        tar_normals = [self.get_normal(tar_points[i]) for i in range(num_vec_pairs)]
        src2tar_trees = [KDTree(tar_points[i]) for i in
                         range(num_vec_pairs)]  # For finding nearest neighbor from src_points to tar_points
        src_points_original = src_points.copy()
        weights = self.pix2wave_map_weights

        for j in tqdm(range(n_iter)):  # set the number of iterations
            src_points = src_points_original.copy()
            src_points_x = np.vstack([
                src_points[0, :, 0] ** i for i in range(dim)[::-1]
            ]).T @ weights
            src_points[..., 0] = src_points_x
            A = []
            b = []

            # mask_robust =
            for pair_ind in range(num_vec_pairs):
                # Create KDTrees for nearest neigbor search
                tar_points_i = tar_points[pair_ind]  # (f, 2)
                src_points_i = src_points[pair_ind]  # (F, 2)
                src_points_original_i = src_points_original[pair_ind]
                tar_normal = tar_normals[pair_ind]
                # src_points_i = src_points_i[mask_robust]
                _, tar_idx = src2tar_trees[pair_ind].query(src_points_i, k=1)
                mask = tar_idx < src2tar_trees[pair_ind].n
                A_i, b_i = self.get_icp_mat(tar_points_i[tar_idx[mask]], tar_normal[tar_idx[mask]],
                                            src_points_original_i[mask],
                                            dim=dim)
                A.append(A_i)
                b.append(b_i)
            A = np.vstack(A)
            b = np.hstack(b)

            weights = np.linalg.lstsq(A, b, None)[0]
        return weights

    def get_icp_mat(self, nn_tar_points, nn_tar_normal, src, dim=1):
        assert len(nn_tar_normal) == len(nn_tar_points) == len(src)

        A = np.vstack([
            src[:, 0] ** i for i in range(dim)[::-1]
        ]).T * nn_tar_normal[:, 0][:, None]
        b = np.sum(nn_tar_normal * nn_tar_points, axis=-1) - nn_tar_normal[:, 1] * src[:, 1]

        return A, b

    def get_normal(self, points):
        diffs = np.diff(points, axis=0)
        diffs = np.vstack([diffs, diffs[-1]])
        tangents = diffs / np.linalg.norm(diffs, axis=1, keepdims=True)  # tangent vector
        normals = np.hstack([-tangents[:, 1:2], tangents[:, 0:1]])  # normal vector as 90 degree rotation of tangent
        return normals

    def get_homogeneous_vec(self, points):
        assert np.ndim(points) == 2, f"dim(points) == {np.ndim(points)} != 2"
        F = points.shape[-1]
        points_h = np.dstack([
            np.repeat(np.arange(F)[None, :], points.shape[0], axis=0),
            points
        ])
        return points_h

    def estimate_sensitivity_core(self, illum, m_0_gt, m_1_gt, ):
        kernel = self.pix2wave_mat(self.wavelength_inds,
                                   self.get_pix2wave_vec(self.pix2wave_map_weights)[:, None],
                                   )
        """
        Main estimation function for sensitivity estimation.
        Refer to Supplementary E. for derivation.
        """
        assert kernel.shape == (self.F, self.f), kernel.shape
        assert kernel.shape == (self.F, self.f), kernel.shape
        assert m_1_gt.shape == (1, self.F, 3), m_1_gt.shape
        assert illum.shape == (1, self.f), illum.shape
        ############# Precompute matrices #############
        cam_basis_in_illum_dim = [self.interp_matrix @ self.spec_basis[ch] for ch in range(3)]

        vec_a = [(
            np.linalg.pinv(kernel @ np.diag(illum.flatten())) @ m_1_gt[..., ch].flatten()
        ).flatten()
            for ch in range(3)]
        assert vec_a[0].shape == (self.f,), vec_a[0].shape
        vec_a = np.array(vec_a)  # [3, f] a_c in supp E.
        diag_a_B_eta = np.vstack([np.diag(vec_a[ch].flatten()) @ self.atten_basis for ch in range(3)])  # [3f, deg]
        diag_B_cam = scipy.linalg.block_diag(
            *cam_basis_in_illum_dim)  # [3f, 3num_basis]
        assert diag_a_B_eta.shape == (3 * self.f, self.num_basis_atten), diag_a_B_eta.shape
        assert diag_B_cam.shape == (3 * self.f, 3 * self.num_basis_ss), diag_B_cam.shape

        ############# A_diff in supp E. #############
        A_diff = np.hstack([diag_a_B_eta, -diag_B_cam])  # A_diff in supp E.
        norm_diff = np.linalg.norm(A_diff, axis=-1) + EPS
        A_diff /= norm_diff[:, None]
        assert A_diff.shape == (3 * self.f, 3 * self.num_basis_ss + self.num_basis_atten), A_diff.shape

        ############# A_dir in supp E. #############
        A_dir = scipy.linalg.block_diag(*[
            (illum @ cam_basis_in_illum_dim[ch]) for ch in range(3)
        ])
        assert A_dir.shape == (3, 3 * self.num_basis_ss), A_dir.shape
        b_dir = m_0_gt.flatten()
        norm_dir = np.linalg.norm(np.hstack([A_dir, b_dir[:, None]]), axis=-1) + EPS
        A_dir /= norm_dir[:, None]
        b_dir /= norm_dir

        zero_A_dir = np.hstack([np.zeros((A_dir.shape[0], self.num_basis_atten)), A_dir])
        A_lag = np.vstack([
            np.hstack([A_diff.T @ A_diff, zero_A_dir.T]),
            np.hstack([zero_A_dir, np.zeros((A_dir.shape[0], A_dir.shape[0]))])
        ])
        b_lag = np.zeros(A_lag.shape[0])
        b_lag[-A_dir.shape[0]:] = b_dir

        norm = np.linalg.norm(np.hstack([A_lag, b_lag[:, None]]), axis=-1) + EPS
        A_lag /= norm[:, None]
        b_lag /= norm

        x = np.linalg.inv(A_lag) @ b_lag
        err = np.linalg.norm(A_lag @ x - b_lag)
        self.cur_err = err
        x = x[:-(A_dir.shape[0])]

        sensitivity_weights = x[self.num_basis_atten:].reshape(3, self.num_basis_ss).T
        light_scales = np.hstack([np.ones(1), 1 / x[self.num_basis_ss * 3: self.num_basis_ss * 3 + self.L - 1]])
        attenuation_weights = x[:self.num_basis_atten]
        return sensitivity_weights, light_scales, attenuation_weights


def linear_interp_matrix(src, target):
    """
    Creates a matrix that, when multiplied with y-values, performs linear interpolation
    for a target point x based on known x-points xp.

    Parameters:
        src (float): The x-coordinate at which to interpolate.
        target (array-like): Known x-coordinates (must be sorted).

    Returns:
        np.ndarray: A matrix that, when multiplied by y-values, gives the interpolated y at x.
    """
    # Find indices for intervals [xp[i], xp[i+1]] where each x lies
    indices = np.searchsorted(target, src) - 1
    indices = np.clip(indices, 0, len(target) - 2)  # Ensure indices are within valid range

    # Calculate alpha and beta for each x
    dx = target[indices + 1] - target[indices]
    alpha = (target[indices + 1] - src) / dx
    beta = (src - target[indices]) / dx

    # Create the interpolation matrix
    interp_matrix = np.zeros((len(src), len(target)))
    interp_matrix[np.arange(len(src)), indices] = alpha
    interp_matrix[np.arange(len(src)), indices + 1] = beta

    return interp_matrix


def run(dataset,
        fluorescent=False,
        **kwargs
        ):
    num_basis = kwargs.pop("num_basis", 12)
    num_basis_atten = kwargs.pop("num_basis_atten", 12)
    # L=1 fixed - select first light source
    from src.utils import camspec_util, io_utils
    wavelength, illum = dataset.load_illum_spec()
    wavelength_cam, cam_spec = dataset.load_cam_spec()
    cam_dataset = camspec_util.load_all_camspec("./data/camspec_dataset")
    spec_basis = np.array(camspec_util.compute_camspec_basis(cam_dataset))
    mean_spec = camspec_util.get_mean_sensitivity()

    wavelength_camdata = cam_dataset["wavelength"][0]
    images = [image.squeeze(0) for image in dataset.images]

    interp_matrix = linear_interp_matrix(src=wavelength, target=wavelength_camdata)  # for aligning the wavelength axis of illumination data and the basis.
    interp_matrix_cam = linear_interp_matrix(src=wavelength, target=wavelength_cam)
    cam_spec = interp_matrix_cam @ cam_spec.T
    assert cam_spec.shape[1] == 3, cam_spec.shape

    m1_fluorecent = dataset.load_fluorescent_image()
    wavelength_fluorescent, illum_fluorescent = dataset.load_fluorescent_spec()
    illum_fluorescent = io_utils.align_frequency(
        wavelength,
        wavelength_fluorescent,
        illum_fluorescent.T).T

    model = SensitivityEstimator(
        num_basis_ss=num_basis,
        num_basis_atten=num_basis_atten,
        fluorescent=fluorescent,
        **kwargs
    )

    model.estimate(illum=illum.squeeze(0), images=images, gt_spec=cam_spec, gt_wavelength=wavelength,
                   spec_basis=spec_basis, sensitivity_mean=mean_spec.T, interp_matrix=interp_matrix,
                   fluorescent_obs=m1_fluorecent, fluorescent_illum=illum_fluorescent,
                   output_dir=dataset.output_dir, mask_light=None)


def run_godox_eosRP(**kwargs):
    config = "data/real/godox_eos/godox_eos_6500.yaml"
    dataset = RealDiffractionDataset(config)
    run(dataset, **kwargs,
        )


def run_godox_sony(**kwargs):
    config = "data/real/godox_sony/godox_sony_6500.yaml"
    dataset = RealDiffractionDataset(config)
    run(dataset, **kwargs,
        )


def run_godox_iphone15promax(**kwargs):
    config = "data/real/godox_iphone15promax/godox_iphone15promax_6500.yaml"
    dataset = RealDiffractionDataset(config)
    run(dataset, **kwargs,
        )


def run_godox_dji_pocket3(**kwargs):
    config = "data/real/godox_dji_pocket3/godox_dji_pocket3_6500.yaml"
    dataset = RealDiffractionDataset(config)
    run(dataset, **kwargs,
        )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", "-m", default="synthetic", type=str)
    args = parser.parse_args()
    global_arg = {
        "num_basis": 7,
        "num_basis_atten": 7,
        "num_pix2wave_weights": 3,
        "max_iter_icp": 500,
        "fluorescent": True,
    }

    if args.mode == "real_godox_eosRP":
        run_godox_eosRP(**global_arg)
    elif args.mode == "real_godox_sony":
        run_godox_sony(**global_arg)
    elif args.mode == "real_godox_iphone15promax":
        run_godox_iphone15promax(**global_arg)
    elif args.mode == "real_godox_dji_pocket3":
        run_godox_dji_pocket3(**global_arg)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
