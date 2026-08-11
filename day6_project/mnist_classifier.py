import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt


# TODO: load and normalize MNIST data
# TODO: build Sequential model with Dense layers
# TODO: compile with adam optimizer and sparse_categorical_crossentropy
# TODO: train for 10 epochs with validation split
# TODO: evaluate on test set (target: >97% accuracy)
# TODO: visualize 5 misclassified examples

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train=x_train/255.0
x_test=x_test/255.0

shape_x_train=x_train.shape
shape_y_train=y_train.shape

model=tf.keras.models.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(64,activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10,activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

temp = model.fit(
    x_train, 
    y_train, 
    epochs=10,       
    batch_size=32, 
    validation_split=0.2
)

model.evaluate(x_test,y_test)
predictions = model.predict(x_test)

predicted_labels = np.argmax(predictions, axis=1)

misclassified = np.where(predicted_labels != y_test)[0]

plt.figure(figsize=(10, 5))

for i in range(5):
    index = misclassified[i]

    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[index], cmap='gray')
    plt.title(f"Actual: {y_test[index]}\nPred: {predicted_labels[index]}")
    plt.axis('off')

plt.tight_layout()
plt.show()