import os
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
from sklearn.utils import class_weight

# ── Config ─────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 4     # 🔥 smaller = better for tiny data
EPOCHS = 20
DATASET_PATH = "/content/dataset"
MODEL_SAVE = "resume_model.keras"

print("Dataset folders:", os.listdir(DATASET_PATH))

# ── Light Augmentation (IMPORTANT) ─────────────
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")

# ── Dataset ────────────────────────────────────
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.3,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.3,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

if len(class_names) != 2:
    raise ValueError("Only 2 classes allowed")

AUTOTUNE = tf.data.AUTOTUNE

def preprocess_train(img, label):
    img = augment(img, training=True)
    img = preprocess_input(img)
    return img, label

def preprocess_val(img, label):
    img = preprocess_input(img)
    return img, label

train_ds = train_ds.map(preprocess_train).cache().shuffle(100).prefetch(AUTOTUNE)
val_ds = val_ds.map(preprocess_val).cache().prefetch(AUTOTUNE)

# ── Compute Class Weights (IMPORTANT) ──────────
labels = []
for _, y in train_ds.unbatch():
    labels.append(y.numpy())

labels = np.array(labels)

weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)

class_weights = {i: weights[i] for i in range(len(weights))}
print("Class weights:", class_weights)

# ── Model ──────────────────────────────────────
base = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    pooling="avg"
)

# 🔥 DO NOT fine-tune for small data
base.trainable = False

x = base.output
x = layers.BatchNormalization()(x)
x = layers.Dense(64, activation="relu")(x)   # 🔥 smaller head
x = layers.Dropout(0.6)(x)                   # 🔥 strong regularization

output = layers.Dense(2, activation="softmax")(x)

model = Model(inputs=base.input, outputs=output)

# ── Compile ───────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(2e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ── Train ─────────────────────────────────────
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(MODEL_SAVE, save_best_only=True)
    ]
)

model.save(MODEL_SAVE)
print("✅ Training Complete")