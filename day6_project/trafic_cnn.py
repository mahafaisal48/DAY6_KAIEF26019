#Used GTSRB dataset.
import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models

DATA_DIR = "F:\\Courses\\Knot Systems\\Day6\\day6_project"
IMG_SIZE = 30
NUM_CLASSES = 43

class_names_in_order = [str(class_id) for class_id in range(NUM_CLASSES)]

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "Train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=64,
    label_mode="int",
    class_names=class_names_in_order,
    validation_split=0.1,
    subset="training",
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "Train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=64,
    label_mode="int",
    class_names=class_names_in_order,
    validation_split=0.1,
    subset="validation",
    seed=42
)

normalization_layer = layers.Rescaling(1.0 / 255)

def normalize_image(image, label):
    image = normalization_layer(image)
    return image, label

train_ds = train_ds.map(normalize_image)
val_ds = val_ds.map(normalize_image)

def load_test_data():
    test_csv = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))
    x, y = [], []
    for row_index in range(len(test_csv)):
        row = test_csv.iloc[row_index]
        img_path = os.path.join(DATA_DIR, row["Path"])
        img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE))
        x.append(np.array(img))
        y.append(row["ClassId"])
    return np.array(x), np.array(y)

x_test, y_test = load_test_data()
x_test = x_test.astype("float32") / 255.0

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

test_loss, test_acc = model.evaluate(x_test, y_test)
print("Test accuracy:", test_acc)

model.save("traffic_model.keras")