import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 24

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "train"   # dataset/train/closed and dataset/train/open

# =========================
# Custom callback: print epoch + metrics clearly
# =========================
class EpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        total = self.params.get("epochs", "?")
        print(f"\n========== Epoch {epoch+1}/{total} START ==========")

    def on_epoch_end(self, epoch, logs=None):
        total = self.params.get("epochs", "?")
        logs = logs or {}
        print(
            f"========== Epoch {epoch+1}/{total} END ==========\n"
            f"loss={logs.get('loss', 0):.4f} | acc={logs.get('accuracy', 0):.4f} | "
            f"val_loss={logs.get('val_loss', 0):.4f} | val_acc={logs.get('val_accuracy', 0):.4f}"
        )

# =========================
# Robust image read (fixes unicode paths + some OneDrive issues)
# =========================
def imread_gray_any_path(img_path: Path):
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)  # read bytes even with weird filename
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)     # decode image bytes
        return img
    except Exception:
        return None

def load_data():
    print(" Using train folder:", DATASET_PATH)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Train path not found: {DATASET_PATH}")

    classes = ["closed", "open"]
    X, y = [], []

    loaded = 0
    skipped = 0

    for label, category in enumerate(classes):
        folder = DATASET_PATH / category
        if not folder.exists():
            available = [p.name for p in DATASET_PATH.iterdir() if p.is_dir()]
            raise FileNotFoundError(
                f"Missing folder: {folder}\n"
                f"Available folders inside {DATASET_PATH}: {available}"
            )

        for img_path in folder.iterdir():
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            image = imread_gray_any_path(img_path)
            if image is None:
                skipped += 1
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            X.append(image)
            y.append(label)
            loaded += 1

    print(f" Loaded images: {loaded}")
    print(f" Skipped unreadable images: {skipped}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    if len(X) == 0:
        raise RuntimeError(
            f" No images were loaded from: {DATASET_PATH}\n"
            f"Fix: Make sure OneDrive files are downloaded (offline), or move dataset خارج OneDrive.\n"
            f"Expected folders:\n"
            f"  {DATASET_PATH / 'open'}\n"
            f"  {DATASET_PATH / 'closed'}"
        )

    return X, y

# =========================
# Load data
# =========================
X, y = load_data()
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# =========================
# Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# Model
# =========================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
    callbacks=[EpochLogger()]
)

model.save(str(BASE_DIR / "eye_state_model.h5"))
print("Model saved as eye_state_model.h5")

# =========================
# Evaluate
# =========================
y_pred = (model.predict(X_test, verbose=0) > 0.5).astype("int32")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f" Test Accuracy: {test_acc:.4f}")

plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("Accuracy Curve")
plt.show()
