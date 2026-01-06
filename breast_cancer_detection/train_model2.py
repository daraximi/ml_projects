import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import matplotlib.pyplot as plt

from imutils import paths
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model

from cancernet import config


# ===============================================================
# Training Configuration
# ===============================================================
NUM_EPOCHS_HEAD = 10        # Train only new head first
NUM_EPOCHS_FINETUNE = 30    # Then fine-tune backbone

INIT_LR = 1e-4              # Head learning rate
FINETUNE_LR = 1e-5          # Lower learning rate for fine-tuning

BS = 32
IMAGE_SIZE = (224, 224)


# ===============================================================
# Dataset & Class Weight Handling
# ===============================================================
trainPaths = list(paths.list_images(config.TRAIN_PATH))
lenTrain = len(trainPaths)
lenVal = len(list(paths.list_images(config.VAL_PATH)))
lenTest = len(list(paths.list_images(config.TEST_PATH)))

trainLabels = [int(p.split(os.path.sep)[-2]) for p in trainPaths]

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(trainLabels),
    y=trainLabels
)
classWeight = dict(enumerate(class_weights))
print("[INFO] Class Weights:", classWeight)


# ===============================================================
# Data Augmentation
# ===============================================================
trainAug = ImageDataGenerator(
    rescale=1/255.0,
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

valAug = ImageDataGenerator(rescale=1/255.0)

trainGen = trainAug.flow_from_directory(
    config.TRAIN_PATH,
    class_mode="categorical",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=True,
    batch_size=BS
)

valGen = valAug.flow_from_directory(
    config.VAL_PATH,
    class_mode="categorical",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BS
)

testGen = valAug.flow_from_directory(
    config.TEST_PATH,
    class_mode="categorical",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BS
)


# ===============================================================
# Build Model (Transfer Learning)
# ===============================================================
print("[INFO] Building model using EfficientNetB0...")

baseModel = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
)

# Freeze all layers initially
baseModel.trainable = False

x = GlobalAveragePooling2D()(baseModel.output)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(2, activation="softmax")(x)

model = Model(inputs=baseModel.input, outputs=output)
print(model.summary())


# ===============================================================
# Compile Model (Stage 1 — Train Head)
# ===============================================================
print("[INFO] Phase 1: Training classification head...")

model.compile(
    optimizer=Adam(learning_rate=INIT_LR),
    loss="binary_crossentropy",
    metrics=["accuracy", "AUC", "Precision", "Recall"]
)

callbacks = [
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint("models/best_head.keras", save_best_only=True)
]

H1 = model.fit(
    trainGen,
    steps_per_epoch=lenTrain // BS,
    validation_data=valGen,
    validation_steps=lenVal // BS,
    class_weight=classWeight,
    epochs=NUM_EPOCHS_HEAD,
    callbacks=callbacks
)


# ===============================================================
# Fine-Tuning Stage
# ===============================================================
print("[INFO] Phase 2: Finetuning model...")

# Unfreeze last 30 layers
baseModel.trainable = True
for layer in baseModel.layers[:-30]:
    layer.trainable = False

# Compile with smaller LR
model.compile(
    optimizer=Adam(learning_rate=FINETUNE_LR),
    loss="binary_crossentropy",
    metrics=["accuracy", "AUC", "Precision", "Recall"]
)

callbacks_ft = [
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
    EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
    ModelCheckpoint("models/breastcancer_finetuned_model.keras", save_best_only=True)
]

H2 = model.fit(
    trainGen,
    steps_per_epoch=lenTrain // BS,
    validation_data=valGen,
    validation_steps=lenVal // BS,
    class_weight=classWeight,
    epochs=NUM_EPOCHS_FINETUNE,
    callbacks=callbacks_ft
)


# ===============================================================
# Save Final Model
# ===============================================================
model.save("models/breastcancer_final.model.keras")
print("[INFO] Model saved successfully!")


# ===============================================================
# Evaluation
# ===============================================================
print("[INFO] Evaluating...")

testGen.reset()
pred_indices = model.predict(testGen, steps=(lenTest // BS) + 1)
pred_indices = np.argmax(pred_indices, axis=1)

print("\nClassification Report:")
print(classification_report(testGen.classes, pred_indices, target_names=testGen.class_indices.keys()))

cm = confusion_matrix(testGen.classes, pred_indices)
total = sum(sum(cm))
accuracy = (cm[0,0] + cm[1,1]) / total
specificity = cm[1,1] / (cm[1,0] + cm[1,1])
sensitivity = cm[0,0] / (cm[0,0] + cm[0,1])

print(cm)
print(f'\nAccuracy: {accuracy:.4f}')
print(f'Specificity: {specificity:.4f}')
print(f'Sensitivity: {sensitivity:.4f}')


# ===============================================================
# Plot Training Performance
# ===============================================================
plt.style.use("ggplot")
plt.figure()
plt.plot(H1.history["loss"] + H2.history["loss"], label="train_loss")
plt.plot(H1.history["val_loss"] + H2.history["val_loss"], label="val_loss")
plt.plot(H1.history["accuracy"] + H2.history["accuracy"], label="train_accuracy")
plt.plot(H1.history["val_accuracy"] + H2.history["val_accuracy"], label="val_accuracy")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig("plot_finetune.png")

print("[INFO] Done.")
