# Deep Learning OCR for Handwritten Japanese Hiragana



## Requirements

- Python 3.10+
- See `requirements.txt` for dependencies

## Dataset

Download the Kaggle dataset [Handwritten Japanese Hiragana Characters](https://www.kaggle.com/datasets/farukece/handwritten-japanese-hiragana-characters) and extract it to `data/raw/`.

The loader expects one folder per class. The Kaggle dataset uses **romaji folder names** (e.g. `aa`, `chi`, `fu`) 
```
data/raw/
├── aa/
├── chi/
├── fu/
└── ...
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Full pipeline** (train + evaluate + plots):

```bash
python main.py
```

**Quick Debug test** (2 epochs per stage, 10% of data):

```bash
python main.py --debug
```

**Skip training or evaluation** (if a checkpoint already exists):

```bash
python main.py --skip_train
python main.py --skip_eval
```

**Predict a single image**:

```bash
python inference/predict.py --image path/to/drawing.png
```

## Configuration

All hyperparameters live in `config.yaml`. You can switch the backbone between `efficientnet_b0` and `resnet18` without code changes.

## Outputs


 `outputs/checkpoints/best_model.pt` | Best model checkpoint |
 `outputs/char_reference_images.json` | One reference image per class |
 `outputs/plots/augmentation_samples.png` | Augmentation preview |
 `outputs/plots/training_curves.png` | Loss and accuracy curves |
 `outputs/plots/confusion_matrix.png` | 46×46 confusion matrix |
 `outputs/plots/per_class_f1.png` | Per-class F1 scores |
 `outputs/plots/prediction_*.png` | Top-5 confidence graphic |




