# 🥽 Glasses Detector

A production-ready deep learning project for detecting PPE eyewear using
**PyTorch** and **EfficientNet-B0**.

## Features

-   EfficientNet-B0 (Transfer Learning)
-   Automatic Mixed Precision (AMP)
-   AdamW Optimizer
-   CosineAnnealingLR Scheduler
-   Early Stopping
-   Resume Training
-   Automatic Class Weights
-   Best Model Checkpoint Saving
-   Webcam Inference
-   Single Image Prediction

## Classes

-   Goggles
-   No_Goggles
-   Normal_Goggles

## Project Structure

``` text
glasses-detector/
├── model.py
├── train.py
├── predict.py
├── webcam.py
├── requirements.txt
├── README.md
├── weights/
│   └── best_model.pth
└── custom/
    └── cropped_dataset/
```

## Installation

``` bash
git clone https://github.com/AdityaCharate1279/glasses-detector.git
cd glasses-detector
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train

``` bash
python train.py
```

## Webcam

``` bash
python webcam.py
```

Press **Q** to quit.

## Predict

``` bash
python predict.py --image path/to/image.jpg
```

## Outputs

-   weights/best_model.pth
-   logs/history.csv
-   plots/loss.png
-   plots/accuracy.png

## Tech Stack

-   Python 3.13
-   PyTorch
-   TorchVision
-   OpenCV
-   NumPy
-   scikit-learn
-   Matplotlib

## Author

**Aditya Charate**

Government College of Engineering, Jalgaon

GitHub: https://github.com/AdityaCharate1279

## License

MIT License
