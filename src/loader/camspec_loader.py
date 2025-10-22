import numpy as np


class Cam:
    def __init__(self, path):
        self.path = path
        self.wavelengths, self.intensities = self.load()

    def load(self):
        import csv
        def str2float(x): return list(map(float, x))
        #     read csv file
        with open(self.path, 'r') as file:
            reader = csv.reader(file, delimiter='\t')
            wavelengths = []
            intensities = []
            for i, row in enumerate(reader):
                if i <= 10:
                    continue
                if row[0] == "END_DATA":
                    break
                wavelengths.append(float(row[0]))
                intensities.append(str2float(row[1:]))
        wavelengths = np.array(wavelengths)
        intensities = np.array(intensities)
        assert wavelengths.shape[0] == intensities.shape[0]
        assert intensities.shape[1] == 3
        return wavelengths * 1e-9, intensities  # [f,], [f,3]

    def plot(self):
        import matplotlib.pyplot as plt
        for i in range(3):
            plt.plot(self.wavelengths, self.intensities[:, i], c=['r', 'g', 'b'][i])
        plt.legend(["R", "G", "B"])

    def write(self, path):
        import csv
        def str2float(x): return list(map(float, x))
        #     read csv file
        header = []
        with open(self.path, 'r') as file:
            reader = csv.reader(file, delimiter='\t')
            wavelengths = []
            intensities = []
            for i, row in enumerate(reader):
                if i <= 10:
                    header.append(row)
                # if row[0] == "END_DATA":
                #     break
                # wavelengths.append(float(row[0]))
                # intensities.append(str2float(row[1:]))
        with open(path, 'w') as file:
            writer = csv.writer(file, delimiter='\t')
            for row in header:
                writer.writerow(row)
            for i in range(self.wavelengths.shape[0]):
                writer.writerow([self.wavelengths[i] * 1e9] + list(self.intensities[i]))
        # wavelengths = np.array(wavelengths)
        # intensities = np.array(intensities)
        # assert wavelengths.shape[0] == intensities.shape[0]
        # assert intensities.shape[1] == 3
        # return wavelengths * 1e-9, intensities  # [f,], [f,3]


def output_diffraction_grating_scaled(input_path, output_path, ratio):
    cam_wo_diffraction = Cam(input_path)
    cam_wo_diffraction.intensities *= ratio[:, None]
    cam_wo_diffraction.write(output_path)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # path = "data/cam_calib/EOS_wo_diffraction/IMG_1154_SS.txt"
    # # path = "data/cam_calib/EOS_wo_diffraction/exp0.250000/images/results/IMG_1154_SS.txt"
    # display = Cam(path)
    # display.intensities /= display.intensities.max()
    # path = "data/cam_calib/EOS_w_diffraction/IMG_1151_SS.txt"
    # display_w_diffraction = Cam(path)
    # display_w_diffraction.intensities /= display_w_diffraction.intensities.max()
    # # display_w_diffraction *=
    # ratio = display_w_diffraction.intensities / (display.intensities + 1e-8)
    # diff = display.intensities - display_w_diffraction.intensities
    #
    # for ch in range(3):
    #     plt.plot(display.wavelengths, display.intensities[:, ch], c=['r', 'g', 'b'][ch], label="wo_diffraction")
    #     plt.plot(display.wavelengths, display_w_diffraction.intensities[:, ch], c=['r', 'g', 'b'][ch], linestyle="--",
    #              label="w_diffraction")
    #     plt.plot(display.wavelengths, diff[:, ch], c=['r', 'g', 'b'][ch])
    # plt.legend()
    # plt.show()
    #
    # for ch in range(3):
    #     a = 0.4 / len(ratio)
    #     ind = len(ratio) // 2
    #     b = ratio[ind, ch] - a * (ind + 1)
    #     print(a,b)
    #     y = a * np.arange(1, len(ratio) + 1) + b
    #     plt.plot(display.wavelengths[10:-10], ratio[:, ch][10:-10], c=['r', 'g', 'b'][ch])
    #     plt.plot(display.wavelengths[10:-10], y[10:-10], c=['r', 'g', 'b'][ch], linestyle="--")
    # plt.show()
    #
    # output_diffraction_grating_scaled(input_path="data/cam_calib/241021_SonyCalibration/DSC00510_SS.txt",
    #                                   output_path="data/cam_calib/241021_SonyCalibration_w_diffraction_demo/DSC00510_SS.txt",
    #                                   ratio=np.median(ratio[:, 1:], axis=1))

    # path = "data/cam_calib/241021_SonyCalibration_w_diffraction_demo/DSC00510_SS.txt"
    path = "data/camspec_dataset/Canon_1D-Mk-III_Jiang-et-al-2013.csv"
    cam = Cam(path)
    cam.plot()
    print(cam.wavelengths)
    # path = "data/cam_calib/241021_SonyCalibration/DSC00510_SS.txt"
    # cam_wo_diffraction = Cam(path)
    # cam_wo_diffraction.plot()
    plt.show()

    # display.plot()
    # plt.show())
