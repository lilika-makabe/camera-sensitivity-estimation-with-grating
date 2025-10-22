import os

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2
import numpy as np
from src.loader.lightspec_loader import Light
from src.loader.diffraction_base_dataset import BaseDiffractionDataset


class RealDiffractionDataset(BaseDiffractionDataset):
    def __init__(self, config_path):
        super(RealDiffractionDataset, self).__init__(config_path)
        self.name = "real"

    def load_illum_spec(self):
        path = self.config["light_spec"]
        disp = Light([path])
        wavelengths, intensities = disp.load()
        self.disp = disp
        assert wavelengths.shape[0] == intensities.shape[0]
        return wavelengths, intensities.T  # [L,f]

    def load_cam_spec(self):
        path = self.config["camspec"]
        from src.loader.camspec_loader import Cam
        cam = Cam(path)
        self.cam = cam
        wavelengths, intensities = cam.load()
        return wavelengths, intensities.T  # [L,f]

    def load_images(self):
        direct_images = self.load_direct_images(self.config["direct_image"])
        diffracted_images = self.load_diffracted_images(self.config["diffracted_image"])
        self.direct_images_max = direct_images.max().item()
        self.diffracted_images_max = diffracted_images.max().item()
        diffracted_images /= direct_images.max()
        direct_images /= direct_images.max()
        L, F = diffracted_images.shape[:2]
        assert direct_images.shape == (L, 3), direct_images.shape
        assert diffracted_images.shape == (L, F, 3), diffracted_images.shape
        return direct_images, diffracted_images

    def load_fluorescent_image(self):
        info = self.config["fluorescent_image"]
        cropped = cv2.imread(info["path"], -1).astype(float)[..., ::-1]

        fluorescent_image = np.median(cropped, axis=0)  # [F,3]
        return fluorescent_image

    def load_fluorescent_spec(self):
        path = self.config["fluorescent_spec"]
        disp = Light([path])
        wavelengths, intensities = disp.load()
        assert wavelengths.shape[0] == intensities.shape[0]
        return wavelengths, intensities.T  # [L,f]

    def load_direct_images(self, info):
        """
        Load direct light observations
        """
        cropped = cv2.imread(info["path"], -1).astype(float)[..., ::-1]
        direct_images = np.median(cropped.reshape(-1, 3), axis=0)[None, ...]  # [1,3]
        assert direct_images.shape == (1, 3), direct_images.shape
        return direct_images

    def load_diffracted_images(self, info):
        """
        Load diffracted light observations
        """
        cropped = cv2.imread(info["path"], -1).astype(float)[..., ::-1]
        diffracted_images = np.median(cropped, axis=0)[None, ...]  # [1,F,3]
        L, F = diffracted_images.shape[0], diffracted_images.shape[1]

        assert diffracted_images.shape == (L, F, 3), diffracted_images.shape
        return diffracted_images
