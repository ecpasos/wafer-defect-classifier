# Note ChatGPT was used to help write this code.
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, regularizers
from sklearn.metrics import confusion_matrix, classification_report

tf.keras.utils.set_random_seed(42)

# ---------------------------
# 1. Load and Clean Data
# ---------------------------
df = pd.read_pickle("waferdata.pkl")

# Unwrap labels
df["labels"] = df["labels"].apply(
    lambda x: x[0] if isinstance(x, (list, np.ndarray)) else x
)
df = df[df["labels"] != "Donut"].reset_index(drop=True)

# The dataset contains exact copies of some wafer maps. Keep one of each so the
# same image can never be in both the training and test sets.
image_keys = df["images"].apply(lambda x: np.asarray(x, dtype="float32").tobytes())
df = df[~image_keys.duplicated()].reset_index(drop=True)
print(f"Unique wafers: {len(df)}")

# ---------------------------
# 2. Preprocess and Split
# ---------------------------
images = np.stack(df["images"].values).astype("float32")
if images.ndim == 4 and images.shape[1] in (1, 3):
    images = np.transpose(images, (0, 2, 3, 1))

# Normalize
if images.max() > 2:
    images = images / 255.0

# Encode
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(df["labels"].values)
num_classes = len(label_encoder.classes_)

# Split BEFORE resampling. The validation and test sets keep the original
# class balance and share no wafers with the training set.
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# ---------------------------
# STRATEGY 1: Balanced Upsampling/Downsampling (training set only)
# ---------------------------
# This gives the model repeated exposure to the rare defects.
target_defect_count = 800  # Upsample defects to this number
target_none_count = 3000   # Downsample none to this number
none_idx = label_encoder.transform(["none"])[0]

balanced_indices = []
for label in np.unique(y_train):
    class_indices = np.where(y_train == label)[0]
    is_none = label == none_idx
    balanced_indices.append(resample(
        class_indices,
        replace=not is_none,  # only defects are duplicated
        n_samples=target_none_count if is_none else target_defect_count,
        random_state=42,
    ))
balanced_indices = np.random.permutation(np.concatenate(balanced_indices))
X_train, y_train = X_train[balanced_indices], y_train[balanced_indices]

print("Balanced Training Distribution:")
print(pd.Series(label_encoder.inverse_transform(y_train)).value_counts())

# ---------------------------
# 3. Improved Model Architecture
# ---------------------------
# 
# We are changing the architecture to preserve fine details (like scratches)
# by removing the second pooling layer.

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    # "nearest" keeps the rotated pixels as clean die values
    layers.RandomRotation(0.2, fill_mode="nearest", interpolation="nearest"),
    # Add slight noise to prevent over-memorizing the upsampled images
    layers.GaussianNoise(0.05) 
])

model = models.Sequential([
    layers.Input(shape=(26, 26, 3)),
    data_augmentation,
    
    # Block 1: Capture broad shapes
    layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(0.001)),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)), # Reduces to 13x13
    
    # Block 2: Capture fine details (Scratches)
    # STRATEGY 2: REMOVE 2nd MAXPOOL. 
    # We keep the size at 13x13 so we don't lose thin lines.
    layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(0.001)),
    layers.Activation('relu'),
    layers.Conv2D(64, (3, 3), padding="same"), # Extra convolution for feature depth
    layers.Activation('relu'),
    # No MaxPooling here!

    layers.Flatten(),
    
    # Dense Layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5), # High dropout to handle the duplicate images
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), # Lower LR for stability
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------
# 4. Train
# ---------------------------
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=80,
    batch_size=64,
    verbose=2,
    callbacks=[
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ],
)

# ---------------------------
# 5. Evaluate
# ---------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")

y_pred_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_prob, axis=1)

print("\nClassification Report:")
print(classification_report(
    y_test, 
    y_pred, 
    target_names=label_encoder.classes_,
    digits=3,
    zero_division=0,
))

# ---------------------------
# 6. Sanity Check on 'Scratch'
# ---------------------------
# Print indices of test set where model predicted Scratch but it wasn't
# This helps you debug if it's still hallucinating scratches.
scratch_idx = label_encoder.transform(['Scratch'])[0]
false_positives = np.where((y_pred == scratch_idx) & (y_test != scratch_idx))[0]
print(f"\nNumber of False Positive Scratches: {len(false_positives)}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Saved for table.py
pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_).to_csv("confusion_matrix.csv")
