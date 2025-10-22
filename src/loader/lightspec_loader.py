import numpy as np


class Light:
    def __init__(self, paths=None):
        self.paths = paths
        if self.paths is not None:
            self.wavelengths, self.intensities = self.load()
            assert self.intensities.shape == (len(self.wavelengths), len(paths))

    def __load_per_ch(self, path):
        import csv
        #     read csv file
        with open(path, 'r') as file:
            reader = csv.reader(file)
            wavelengths, intensities = [row for row in reader]

        def str2float(x): return list(map(float, x))
        wavelengths = np.array(str2float(wavelengths))
        intensities = np.array(str2float(intensities))
        assert wavelengths.shape[0] == intensities.shape[0]
        return wavelengths * 1e-9, intensities  # [f,], [f,]

    def load(self):
        wavelengths = []
        intensities = []
        for i, path in enumerate(self.paths):
            wave, int = self.__load_per_ch(path)
            if i != 0:
                assert np.array_equal(wavelengths[-1], wave)
            wavelengths.append(wave)
            intensities.append(int)
        intensities = np.array(intensities).T
        assert wavelengths[0].shape[0] == intensities.shape[0]
        assert intensities.shape[1] == len(self.paths)

        wavelength = wavelengths[0]
        crop_mask = np.logical_and(wavelength >= 400 * 1e-9, wavelength <= 720 * 1e-9)
        wavelength = wavelength[crop_mask]
        illum = intensities[crop_mask]
        illum /= np.max(illum, axis=0, keepdims=True)  # To simulate unknown light intensity scale.
        return wavelength, illum

    def plot(self, normalize=False, **kwargs):
        import matplotlib.pyplot as plt
        if normalize:
            intensities = self.intensities / self.intensities.max()
        else:
            intensities = self.intensities
        plt.plot(self.wavelengths, intensities, **kwargs)
        # plt.legend(["R", "G", "B"])
