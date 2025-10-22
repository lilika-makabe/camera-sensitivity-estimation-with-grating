# Spectral Sensitivity Estimation with an Uncalibrated Diffraction Grating
This is the project page for our ICCV 2025 paper: "Spectral Sensitivity Estimation with an Uncalibrated Diffraction Grating" by Lilika Makabe, Hiroaki Santo, Fumio Okura, Michael S. Brown, and Yasuyuki Matsushita


*Abstract* - This paper introduces a practical and accurate calibration method for camera spectral sensitivity using a diffraction grating. Accurate calibration of camera spectral sensitivity is crucial for various computer vision tasks, including color correction, illumination estimation, and material analysis. Unlike existing approaches that require specialized narrow-band filters or reference targets with known spectral reflectances, our method only requires an uncalibrated diffraction grating sheet, readily available off-the-shelf. By capturing images of the direct illumination and its diffracted pattern through the grating sheet, our method estimates both the camera spectral sensitivity and the diffraction grating parameters in a closed-form manner. Experiments on synthetic and real-world data demonstrate that our method outperforms conventional reference target-based methods, underscoring its effectiveness and practicality.

[[paper]](https://drive.google.com/file/d/1ceDNvFaELLHSDIt18M_tCZoKuJcKm4CV/view)
[[supp]](https://drive.google.com/file/d/1yM8o_mpmwZ0cqikYijbsh-e3xWdt_d_a/view)



# Environment 
We have checked the code under Python3.12.3.
You can install the dependencies as
```
python -m venv venvs/camspec_grating
source venvs/camspec_grating/bin/activate
pip install -r environments/requirements.txt
export OPENCV_IO_ENABLE_OPENEXR=1
```

# Run and Eval on Our Dataset
You can download the real-world data and opensource camera spectral sensitivity dataset here.
Huge thanks to the prior work ~{link} ~{link} for the dataset!
After downloading the data, your data structure should be
```
repo_root
|- src
|- environments
|- data
    |- real (contains realworld data, from the link)
    |- cam_calib (contains GT from our data)
    |- camspec_dataset (contains the camera spectral dataset, from the link)
```
After installing the dependincies, you can estimate the sensitivity as 
```
PYTHONPATH=./ bash src/run_ours_real.sh
```
this will output the estimation of all the real-world data as in paper.

# ToDo
/checkmark Realse the code
/checkmark Release the data
/checkmark Minor Refactor
/checkmark Add Dockerfile for environment



# Spectral Sensitivity Estimation with an Uncalibrated Diffraction Grating

This is the project page for our **ICCV 2025** paper:  
**“Spectral Sensitivity Estimation with an Uncalibrated Diffraction Grating”**  
by *Lilika Makabe, Hiroaki Santo, Fumio Okura, Michael S. Brown, and Yasuyuki Matsushita*

---

## 📝 Abstract
This paper introduces a practical and accurate calibration method for camera spectral sensitivity using a diffraction grating. Accurate calibration of camera spectral sensitivity is crucial for various computer vision tasks, including color correction, illumination estimation, and material analysis.

Unlike existing approaches that require specialized narrow-band filters or reference targets with known spectral reflectances, our method only requires an **uncalibrated diffraction grating sheet**, readily available off-the-shelf.

By capturing images of the direct illumination and its diffracted pattern through the grating sheet, our method estimates both:

- The camera spectral sensitivity  
- The diffraction grating parameters  

in a **closed-form** manner.

Experiments on synthetic and real-world data demonstrate that our method outperforms conventional reference target-based methods, underscoring its effectiveness and practicality.

📄 [Paper](https://arxiv.org/html/2508.00330v1)

📁 [Real-world data+](https://drive.google.com/drive/folders/1RbSQoDIuygaC_tRaqMGOTYMZop8xvgE8?usp=sharing)

To set up the environment:

```bash
python -m venv venvs/camspec_grating
source venvs/camspec_grating/bin/activate
pip install -r environments/requirements.txt
export OPENCV_IO_ENABLE_OPENEXR=1
```
Operation checked under Python 3.12.3.


---

## ▶️ Run and Evaluate on Our Dataset

You can download the [real-world data](https://drive.google.com/drive/folders/1RbSQoDIuygaC_tRaqMGOTYMZop8xvgE8?usp=sharing) and open-source camera spectral sensitivity dataset from the links below.  
Huge thanks to the prior work for providing the datasets! ([Jiang2013](https://www.gujinwei.org/research/camspec/camspec.pdf), [Solomatov2023](https://arxiv.org/pdf/2304.11549))

After downloading, your directory structure should look like:

```
repo_root/
├─ src/
├─ environments/
└─ data/
   ├─ real/           # Real-world data
   ├─ cam_calib/      # Ground truth sensitivity from our data
   ├─ light_calib/      # Light spectra from our data
   └─ camspec_dataset/ # Camera spectral dataset from prior work
```

To estimate spectral sensitivity:

```bash
PYTHONPATH=./ bash src/run_ours_real.sh
```

This will output the estimation results for all real-world data as shown in the paper.


---

## ✅ ToDo

- [x] Release the code  
- [x] Release the data  
- [ ] Minor refactor  
- [ ] Add Dockerfile for environment


## Citation
```
@inproceedings{makabe2025iccv,
title = {Spectral sensitivity estimation with an uncalibrated diffraction grating},
author = {Lilika Makabe and Hiroaki Santo and Fumio Okura and Michael S. Brown and Yasuyuki Matsushita},
url = {https://arxiv.org/abs/2508.00330},
year = {2025},
date = {2025-10-19},
urldate = {2025-10-19},
booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
keywords = {F_Okura, Y_Matsushita},
pubstate = {forthcoming},
tppubtype = {inproceedings}
}
```