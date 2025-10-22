import os

from torch.utils.data import Dataset

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import yaml


class BaseDiffractionDataset(Dataset):
    def __init__(self, config_path):
        super(BaseDiffractionDataset, self).__init__()
        self.config_path = config_path
        with open(config_path, 'r') as yml:
            self.config = yaml.safe_load(yml)
        self.set_output_dir()
        self.illum = self.load_illum_spec()[1]
        self.images = self.load_images()

    def __len__(self):
        return 1

    def __getitem__(self, index):
        illum = self.load_illum_spec()[1]
        images = self.load_images()
        return illum, images

    def set_output_dir(self):
        self.output_dir = self.config["output_dir"]
        os.makedirs(self.output_dir, exist_ok=True)

    def load_illum_spec(self):
        """
        return wavelengths and intensities as torch.Tensor
        :return:
        """
        raise NotImplementedError
        # return wavelengths_torch, intensities_torch.T # [L,f]

    def load_cam_spec(self):
        """
        return wavelengths and intensities as torch.Tensor
        :return:
        """
        raise NotImplementedError
        # return wavelengths_torch, intensities_torch.T # [L,f]

    def load_images(self):
        direct_images = self.load_direct_images(self.config["direct_path"])
        diffracted_images = self.load_diffracted_images(self.config["diffracted_path"])
        return direct_images, diffracted_images

    def crop_image(self, images, info):
        """
        helper function to crop images
        :param images:
        :param info:
        :return:
        """
        start_inds = info["start"]
        if info.get("shift") is not None:
            shift = info["shift"]
            end_inds = [start_inds[0] + shift[0], start_inds[1] + shift[1]]
        elif info.get("end") is not None:
            end_inds = info["end"]
        else:
            raise ValueError("either shift or end should be provided")
        if start_inds[0] != end_inds[0]:
            cropped = images[start_inds[0]:end_inds[0], start_inds[1]:end_inds[1]]
        else:
            cropped = images[start_inds[0], start_inds[1]:end_inds[1]]
        return cropped

    def load_direct_images(self, path):
        raise NotImplementedError

    def load_diffracted_images(self, path):
        raise NotImplementedError
