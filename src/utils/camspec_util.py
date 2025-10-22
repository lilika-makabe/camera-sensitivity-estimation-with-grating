import os
import numpy as np


TEST_DATA = {
    # "Canon_600D_Jiang-et-al-2013",
    "Olympus_EPL2_Jiang-et-al-2013",
    "iPhone_12-Pro-Max_Tominaga_etal_2021",
    "Pentax_K5_Jiang-et-al-2013",
    "Samsung_Galaxy-S20_Tominaga_etal_2021",
    # "Panasonic_DMCL-X5_Berra-et-al-2015",
    "Canon_20D_Jiang-et-al-2013",
    # "Leica_M8_Mauer-2009"
    # "Canon_1Ds-Mk-II_Akkaynak-et-al-2011",
    # "Canon_5D-Mk-II_Jiang-et-al-2013",
    # "Canon_5D-Mk-II_Kawakami-et-al-2013",
    # "Nikon_D3_Brady-2009"
}
CUSTOM_DISPLAY = {
    "godox_6500": "data/light_calib/godox_led6r_6500_dd/spectral.csv",
    "godox_3200": "data/light_calib/godox_led6r_3200_dd/spectral.csv"
}


def read_camspec_data(path="data/camspec_database.txt"):
    eps = 0.1
    spec_dict = {}
    with open(path, "r") as f:
        while True:
            name = f.readline().strip()
            if name == "":
                break
            data = [list(map(float, f.readline().split())) for _ in range(3)]
            spec_dict[name] = np.array(data)
    wavelengths = np.linspace(400, 720, len(data[0])) * 1e-9
    return spec_dict, wavelengths


def plot_camspec(spec_dict, name="Canon 1DMarkIII"):
    import matplotlib.pyplot as plt
    data = spec_dict[name]
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.plot(np.linspace(400, 720, len(data[0])), data[0], label=name, color="red")
    plt.plot(np.linspace(400, 720, len(data[1])), data[1], label=name, color="green")
    plt.plot(np.linspace(400, 720, len(data[2])), data[2], label=name, color="blue")
    plt.show()

    pass


def load_all_camspec(root="./data/camspec_dataset"):
    """
    Load all camera spectral sensitivities from the given root directory.
    """
    import glob
    import csv

    paths = glob.glob(f"{root}/*.csv")
    all_data = {"R": [],
                "G": [],
                "B": [],
                "wavelength": [],
                "name": []}
    assert len(paths) > 0, f"no files found in {root}"
    for path in paths:
        with open(path, "r") as f:
            reader = csv.reader(f)
            data = list(reader)
            data = np.array(data[1:]).astype(float)
            all_data["wavelength"].append(data[:, 0] * 1e-9)
            all_data["R"].append(data[:, 1])
            all_data["G"].append(data[:, 2])
            all_data["B"].append(data[:, 3])
            all_data["name"].append(os.path.splitext(os.path.basename(path))[0])

    for key in all_data.keys():
        all_data[key] = np.array(all_data[key])
    return all_data


def get_mean_sensitivity():
    data_dict = load_all_camspec()
    n, f = data_dict["R"].shape
    R_mat = data_dict["R"].T / np.max(data_dict["R"].T, axis=0, keepdims=True)
    G_mat = data_dict["G"].T / np.max(data_dict["G"].T, axis=0, keepdims=True)
    B_mat = data_dict["B"].T / np.max(data_dict["B"].T, axis=0, keepdims=True)
    mask = get_train_mask(data_dict)
    R_mat = R_mat[:, mask]
    G_mat = G_mat[:, mask]
    B_mat = B_mat[:, mask]
    mean_R, mean_G, mean_B = np.mean(R_mat, axis=1), np.mean(G_mat, axis=1), np.mean(B_mat, axis=1)
    return np.array([mean_R, mean_G, mean_B])


def get_train_mask(data_dict, additional_test_data=[]):
    if len(additional_test_data) != 0:
        test_data = TEST_DATA + additional_test_data
    else:
        test_data = TEST_DATA
    mask = np.array([item not in test_data for item in data_dict["name"]], dtype=bool)
    return mask


def compute_camspec_basis(data_dict,):
    """
    Compute the basis of the camera spectral sensitivities.
    """

    n, f = data_dict["R"].shape
    R_mat = data_dict["R"].T / np.max(data_dict["R"].T, axis=0, keepdims=True)
    G_mat = data_dict["G"].T / np.max(data_dict["G"].T, axis=0, keepdims=True)
    B_mat = data_dict["B"].T / np.max(data_dict["B"].T, axis=0, keepdims=True)
    mask = get_train_mask(data_dict)
    R_mat = R_mat[:, mask]
    G_mat = G_mat[:, mask]
    B_mat = B_mat[:, mask]
    basis_R = np.linalg.eigh(R_mat @ R_mat.T)[1][:, ::-1]
    basis_G = np.linalg.eigh(G_mat @ G_mat.T)[1][:, ::-1]
    basis_B = np.linalg.eigh(B_mat @ B_mat.T)[1][:, ::-1]
    assert basis_R.shape == basis_G.shape == basis_B.shape == (
        f, f), f"basis_R.shape: {basis_R.shape}, basis_G.shape: {basis_G.shape}, basis_B.shape: {basis_B.shape}"

    return basis_R, basis_G, basis_B


def plot_wavelengths(data_dict):
    """
    Plot the wavelengths of the camera spectral sensitivities.
    """
    import matplotlib.pyplot as plt
    for i in range(len(data_dict["name"])):
        plt.plot(data_dict["wavelength"][i], marker="o")
    # print(np.all(data_dict["wavelength"]==data_dict["wavelength"][0]))
    plt.show()


def plot_basis(basis_R, basis_G, basis_B):
    """
    Plot the basis of the camera spectral sensitivities.
    """
    import matplotlib.pyplot as plt
    plt.plot(basis_R, color="red")
    plt.plot(basis_G, color="green")
    plt.plot(basis_B, color="blue")
    plt.show()


def plot_camspec_data(data_dict, ):
    """
    Plot all the camera spectral sensitivities data.
    """
    import matplotlib.pyplot as plt
    for i in range(len(data_dict["name"])):
        plt.plot(data_dict["wavelength"][i], data_dict["R"][i], color="red", label=f"{data_dict['name'][i]}_R", alpha=0.2)
        plt.plot(data_dict["wavelength"][i], data_dict["G"][i], color="green", alpha=0.2)
        plt.plot(data_dict["wavelength"][i], data_dict["B"][i], color="blue", alpha=0.2)
    plt.legend()
    plt.show()


def plot_ieee_illums(wavelengths_ref=np.arange(300, 800, 10)):
    import colour
    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    light_sources = [
        "D50",
        # "D55",
        # "D60",
        "D65",
        # "D75", "E",
        # "FL1", "FL2", "FL3", "FL4", "FL5", "FL6", "FL7", "FL8", "FL9", "FL10", "FL11", "FL12",
        # "FL3.1", "FL3.2", "FL3.3", "FL3.4", "FL3.5", "FL3.6", "FL3.7", "FL3.8", "FL3.9", "FL3.10", "FL3.11", "FL3.12",
        # "FL3.13", "FL3.14", "FL3.15",
        # "HP1", "HP2", "HP3", "HP4", "HP5",
        # "LED-B1", "LED-B2", "LED-B3", "LED-B4", "LED-B5",
        # "LED-BH1", "LED-RGB1",
        "LED-V1", "LED-V2",
        # "ID65", "ID50",
        "ISO 7589 Photographic Daylight", "ISO 7589 Sensitometric Daylight",
        "ISO 7589 Studio Tungsten",
        # "ISO 7589 Sensitometric Studio Tungsten",
        # "ISO 7589 Photoflood", "ISO 7589 Sensitometric Photoflood", "ISO 7589 Sensitometric Printer"
    ]

    for name in light_sources:
        illuminant = colour.SDS_ILLUMINANTS[name]
        intensities = illuminant.function(wavelengths_ref)
        plt.plot(wavelengths_ref, intensities / intensities.max(), label=name)
    plt.legend()
    plt.show()


def main():
    # plot_ieee_illums()
    data = load_all_camspec()
    plot_camspec_data(data)


if __name__ == '__main__':
    main()
