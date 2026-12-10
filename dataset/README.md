# Dataset folder

Place your eye images here (not included in the repository).
Source: [Drowsiness_dataset by Dheeraj Perumandla (Kaggle)](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset). Only the `Closed` and `Open` classes are used.

```
dataset/
├── train/
│   ├── closed/   # images of closed eyes
│   └── open/     # images of open eyes
└── test/
    ├── closed/
    └── open/
```

`train_model.py` reads `dataset/train/closed` and `dataset/train/open`.
