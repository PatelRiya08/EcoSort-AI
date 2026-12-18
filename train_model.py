
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

DATASET_DIR = Path("dataset_split")
MODEL_DIR = Path("model")

MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 15

SEED = 42

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. LOAD DATASET
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nCategories:", class_names)

# Check that all datasets use the same class order
assert val_ds.class_names == class_names, "Validation class order mismatch!"
assert test_ds.class_names == class_names, "Test class order mismatch!"

# Save category names
with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

# ==========================================
# 3. CHECK DATASET DISTRIBUTION
# ==========================================

class_counts = {}

for name in class_names:
    folder = DATASET_DIR / "train" / name

    image_count = sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp", ".gif"]
    )

    class_counts[name] = image_count

print("\nTraining Dataset Distribution:")

for name, count in class_counts.items():
    print(f"{name}: {count} images")

if any(count == 0 for count in class_counts.values()):
    raise ValueError("At least one category has no training images.")

# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

total_images = sum(class_counts.values())

class_weights = {
    index: total_images / (num_classes * class_counts[name])
    for index, name in enumerate(class_names)
}

print("\nClass Weights:")

for index, weight in class_weights.items():
    print(f"{class_names[index]}: {weight:.3f}")

# ==========================================
# 5. OPTIMIZE DATA LOADING
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ==========================================
# 6. DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
], name="data_augmentation")

# ==========================================
# 7. LOAD MOBILENETV2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ==========================================
# 8. BUILD CLASSIFICATION MODEL
# ==========================================

inputs = layers.Input(shape=(160, 160, 3))

x = data_augmentation(inputs)

# Correct MobileNetV2 preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# ==========================================
# 9. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 10. CALLBACKS
# ==========================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_DIR / "best_e_waste_model.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# ==========================================
# 11. TRAIN MODEL
# ==========================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],
    class_weight=class_weights
)

# ==========================================
# 12. LOAD BEST MODEL
# ==========================================

best_model_path = MODEL_DIR / "best_e_waste_model.keras"

model = tf.keras.models.load_model(best_model_path)

# ==========================================
# 13. TEST DATASET EVALUATION
# ==========================================

test_loss, test_accuracy = model.evaluate(test_ds)

print("\n================================")
print("TEST DATASET RESULTS")
print("================================")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 14. GENERATE PREDICTIONS
# ==========================================

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)

# ==========================================
# 15. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    )
)

# ==========================================
# 16. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(num_classes))
)

print("\nCONFUSION MATRIX")
print(cm)

plt.figure(figsize=(9, 7))

plt.imshow(cm, interpolation="nearest")
plt.title("EcoSort AI - Confusion Matrix")
plt.colorbar()

plt.xticks(
    range(num_classes),
    class_names,
    rotation=45
)

plt.yticks(
    range(num_classes),
    class_names
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()

plt.savefig(
    MODEL_DIR / "confusion_matrix.png",
    dpi=150
)

plt.show()

# ==========================================
# 17. SAVE FINAL MODEL
# ==========================================

final_model_path = MODEL_DIR / "e_waste_mobilenetv2.keras"

model.save(final_model_path)

print("\n================================")
print("ECOSORT AI TRAINING COMPLETED!")
print("================================")

print("Model saved:", final_model_path)
print("Categories saved:", MODEL_DIR / "class_names.json")
print("Confusion matrix saved:", MODEL_DIR / "confusion_matrix.png")
