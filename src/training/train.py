import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# =========================
# SETTINGS
# =========================
IMG_SIZE = 224

DATASET_PATH = "dataset/facemaskdata/data"

categories = ["with_mask", "without_mask"]

data = []
labels = []

print("Loading dataset...")

# =========================
# LOAD DATA
# =========================
for category in categories:
    path = os.path.join(DATASET_PATH, category)

    print("Loading:", path)

    if not os.path.exists(path):
        print("Path not found:", path)
        continue

    for img in os.listdir(path):
        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image)
            labels.append(categories.index(category))

        except:
            pass

# =========================
# CONVERT DATA
# =========================
data = np.array(data, dtype="float32") / 255.0
labels = np.array(labels)

labels = to_categorical(labels, 2)

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# =========================
# MOBILE NET V2 MODEL
# =========================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(2, activation="softmax")
])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================
# TRAIN
# =========================
print("Training started...")

model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32
)

# =========================
# SAVE MODEL
# =========================
os.makedirs("models", exist_ok=True)

model.save("models/mask_detector.h5")

print("Model saved successfully!")