import os
import cv2
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

IMG_SIZE = 64

X = []
y = []


def load_train_images(folder):
    if not os.path.exists(folder):
        print("❌ Folder not found:", folder)
        return

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        name = img_name.lower()

        if name.startswith("cat"):
            label = 0
        elif name.startswith("dog"):
            label = 1
        else:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img.flatten())
        y.append(label)

load_train_images("train/train")

print("✅ Cats:", y.count(0))
print("✅ Dogs:", y.count(1))

X = np.array(X)
y = np.array(y)

print("Training images loaded:", X.shape)


if len(X) == 0:
    raise ValueError("❌ No training images loaded. Check train/train folder.")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC(kernel="linear")
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("🎯 Model Accuracy:", accuracy_score(y_test, y_pred))

test_images = []
test_ids = []

test_folder = "test1"

for img_name in os.listdir(test_folder):
    img_path = os.path.join(test_folder, img_name)

    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    test_images.append(img.flatten())
    test_ids.append(os.path.splitext(img_name)[0])

test_images = np.array(test_images)

predictions = model.predict(test_images)


submission = pd.DataFrame({
    "id": test_ids,
    "label": predictions
})

submission.to_csv("my_submission.csv", index=False)

print("✅ SUCCESS: my_submission.csv created")
