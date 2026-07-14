import tensorflow as tf
import numpy as np
from tensorflow.keras.datasets import cifar10

# Load trained model
model = tf.keras.models.load_model("model/image_classifier.keras")

# Load test data
(_, _), (x_test, y_test) = cifar10.load_data()

# Normalize
x_test = x_test / 255.0

# Predict first image
prediction = model.predict(x_test[:1])

classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

predicted = np.argmax(prediction)

print("Predicted Class:", classes[predicted])
print("Actual Class:", classes[y_test[0][0]])