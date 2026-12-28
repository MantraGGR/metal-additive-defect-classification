# Metal Additive Manufacturing Defect Classification

Our objective is to classify real 3D printing inspection images as defective or non-defective

```
pip install numpy pandas matplotlib scikit-learn pillow jupyter torch torchvision python-dotenv
```

To run the model, download "Original Images and Manual Labels.zip" from the link below and unzip it. Then copy `.env.example` to `.env`, set `IMG_PATH` to the unzipped folder, and run:

```
python pre-process/make_patches.py
python model/train.py
```

# Data Set
Data Set Link to the original Folder: https://zenodo.org/records/14996806?utm_source=chatgpt.com&preview_file=Croped+Defects+and+Classification.zip
I used the top one "Croped Defects and Classification.zip" I think its supposed to be "cropped" but whatever 

The model results use "Original Images and Manual Labels.zip" from the same page. Dataset by Yin, Akmal, Salmi and Björkstrand (Aalto University), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://doi.org/10.5281/zenodo.14996806

# Results
- **Dataset bias:** in the cropped powder-bed (PB) images, width, height and aspect ratio alone gave 100% test accuracy, because only the defect images were cropped.
- **Fix:** we cut 123,208 patches (128×128) from the original PB images and labelled them using the researchers' defect boxes.
- **Model:** a pretrained ResNet18, trained on two builds and tested on the third. PR-AUC runs from 0 to 1, and higher is better.

| Unseen test build | PR-AUC | Precision | Recall | PR-AUC using brightness only |
|---|---|---|---|---|
| Dec 2021 | 0.42 | 86% | 12% | 0.20 |
| 26 Feb 2024 | 0.91 | 89% | 83% | 0.32 |
| 18 Mar 2024 | 0.98 | 97% | 77% | 0.42 |

- **Conclusion:** the model learns real defect features and works well on both 2024 builds, but it misses most of the fainter defects in Dec 2021.
- **Limits:** this is one training run on three builds, ambiguous patches were excluded, and some defects may be unlabelled.




