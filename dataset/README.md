# Dataset folder

Place your eye images here (not included in the repository):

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
