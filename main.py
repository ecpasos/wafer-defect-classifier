# Note ChatGPT was used to help write this code.
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample, class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.metrics import confusion_matrix, classification_report
# ---------------------------
# 1. Load and Clean Data
# ---------------------------
df = pd.read_pickle("waferdata.pkl")

# Unwrap labels
df["labels"] = df["labels"].apply(
    lambda x: x[0] if isinstance(x, (list, np.ndarray)) else x
)
df = df[df["labels"] != "Donut"].reset_index(drop=True)

# ---------------------------
# STRATEGY 1: Balanced Upsampling/Downsampling
# ---------------------------
# We want roughly 500 'none' and ~200 of EACH defect type.
# This gives the model repeated exposure to the rare defects.

df_balanced_list = []
target_defect_count = 200  # Upsample defects to this number
target_none_count = 600    # Downsample none to this number

unique_labels = df["labels"].unique()

for label in unique_labels:
    df_subset = df[df["labels"] == label]
    n_samples = len(df_subset)
    
    if label == "none":
        # Downsample 'none'
        df_resampled = resample(df_subset, replace=False, n_samples=target_none_count, random_state=42)
    else:
        # Upsample defects (replace=True allows duplication)
        # If a class has > target, use all of them (don't downsample defects)
        if n_samples < target_defect_count:
            df_resampled = resample(df_subset, replace=True, n_samples=target_defect_count, random_state=42)
        else:
            df_resampled = df_subset
            
    df_balanced_list.append(df_resampled)

df_balanced = pd.concat(df_balanced_list)
# Shuffle the dataset
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print("Balanced Distribution:")
print(df_balanced["labels"].value_counts())

# Stack images
images = np.stack(df_balanced["images"].values)
labels_str = df_balanced["labels"].values

# ---------------------------
# 2. Preprocess
# ---------------------------
if images.ndim == 4 and images.shape[1] in (1, 3):
    images = np.transpose(images, (0, 2, 3, 1))

# Normalize
if images.max() > 2:
    images = images.astype("float32") / 255.0
else:
    images = images.astype("float32")

# Encode
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels_str)
num_classes = len(label_encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.15, random_state=42, stratify=labels
)

# ---------------------------
# 3. Improved Model Architecture
# ---------------------------
# 
# We are changing the architecture to preserve fine details (like scratches)
# by removing the second pooling layer.

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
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
    validation_split=0.2,
    epochs=35, 
    batch_size=32,
    verbose=1,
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
    target_names=label_encoder.classes_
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