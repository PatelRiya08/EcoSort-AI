
import tensorflow as tf
import numpy as np
import json

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load trained model
model = tf.keras.models.load_model(
    "model/e_waste_mobilenetv2.keras"
)

# 2. Load class names
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

# 3. Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/test",
    image_size=(160, 160),
    batch_size=16,
    shuffle=False
)

# 4. Get actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

# 5. Predict categories
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# 6. Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# 7. Classification report
print("\nClassification Report:\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# 8. Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues",
    colorbar=False
)

plt.title("E-Waste AI Confusion Matrix")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
print("=====================================")
