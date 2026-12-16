import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras import layers, models

# For reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ---------------------------
# 1. Load data
# ---------------------------
# waferdata.pkl is a pandas DataFrame with:
#   - "images": 3x26x26 images (channels_first) or similar
#   - "labels": like ['none'], ['Loc'], etc.

df = pd.read_pickle("waferdata.pkl")

# Unwrap labels from ['Label'] → 'Label' if needed
df["labels"] = df["labels"].apply(
    lambda x: x[0] if isinstance(x, (list, np.ndarray)) else x
)

# Drop the 'Donut' class (only 1 sample → breaks stratified split)
df = df[df["labels"] != "Donut"].reset_index(drop=True)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1. Load Data
# ---------------------------
df = pd.read_pickle("waferdata.pkl")

# Unwrap labels if they are in lists ['Label'] -> 'Label'
df["labels"] = df["labels"].apply(
    lambda x: x[0] if isinstance(x, (list, np.ndarray)) else x
)

# ---------------------------
# 2. Chart 1: Class Distribution (Bar Chart)
# ---------------------------
class_counts = df["labels"].value_counts()
labels = class_counts.index
counts = class_counts.values

plt.figure(figsize=(12, 6))

# Create bar chart
bars = plt.bar(labels, counts, color='skyblue', edgecolor='black')

plt.title("Defect Class Distribution (Log Scale)", fontsize=14)
plt.xlabel("Defect Type", fontsize=12)
plt.ylabel("Count (Log Scale)", fontsize=12)
plt.xticks(rotation=45)

# Use Log scale because 'none' class is huge
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Add text numbers above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, 
        height, 
        f'{int(height)}', 
        ha='center', 
        va='bottom', 
        fontsize=10, 
        fontweight='bold'
    )

plt.tight_layout()
plt.show()

# ---------------------------
# 3. Chart 2: Pixel Intensity (Histogram)
# ---------------------------
# Stack all images and flatten to 1D array
images = np.stack(df["images"].values)
all_pixels = images.flatten()

plt.figure(figsize=(10, 5))

# Create histogram
plt.hist(all_pixels, bins=50, color='gray', edgecolor='black', log=True)

plt.title("Pixel Intensity Distribution", fontsize=14)
plt.xlabel("Pixel Value", fontsize=12)
plt.ylabel("Frequency (Log Scale)", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# ---------------------------
# 4. Diagnostic Print
# ---------------------------
print(f"Min Pixel Value: {all_pixels.min()}")
print(f"Max Pixel Value: {all_pixels.max()}")
if all_pixels.max() <= 2:
    pass
    # print("CONCLUSION: Data is likely Discrete (0, 1, 2
# ---------------------------
# 1. Load Data
# ---------------------------
df = pd.read_pickle("waferdata.pkl")

# Unwrap labels if they are in lists ['Label'] -> 'Label'
df["labels"] = df["labels"].apply(
    lambda x: x[0] if isinstance(x, (list, np.ndarray)) else x
)

# ---------------------------
# 2. Histogram 1: Class Distribution (The Imbalance)
# ---------------------------
plt.figure(figsize=(12, 6))
class_counts = df["labels"].value_counts()
sns.barplot(x=class_counts.index, y=class_counts.values, palette="viridis")

plt.title("Original Class Distribution (Log Scale Recommended)", fontsize=15)
plt.xlabel("Defect Type")
plt.ylabel("Count")
plt.xticks(rotation=45)

# Add text labels above bars
for i, count in enumerate(class_counts.values):
    plt.text(i, count, str(count), ha='center', va='bottom', fontweight='bold')

# Use Log scale because 'none' is so much larger than others
plt.yscale('log') 
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ---------------------------
# 3. Histogram 2: Pixel Intensity (Normalization Check)
# ---------------------------
# Flatten all images into one giant array of pixels to see the distribution
images = np.stack(df["images"].values)
all_pixels = images.flatten()

plt.figure(figsize=(10, 5))
plt.hist(all_pixels, bins=50, color='gray', log=True)
plt.title("Pixel Intensity Distribution")
plt.xlabel("Pixel Value")
plt.ylabel("Frequency (Log Scale)")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

# Quick sanity check print
print(f"Min Pixel Value: {all_pixels.min()}")
print(f"Max Pixel Value: {all_pixels.max()}")


# # ---------------------------
# # 2. Prepare images and labels
# # ---------------------------

# # Stack images: many wafer datasets store them as (3, 26, 26)
# images = np.stack(df["images"].values).astype("float32")  # (N, C, H, W) or (N, H, W)

# labels_str = df["labels"].values  # (N,)

# print("Raw images shape:", images.shape)

# # Handle shapes:
# # - If (N, 26, 26): add channel dim → (N, 26, 26, 1)
# # - If (N, 3, 26, 26) or (N, 1, 26, 26): transpose → (N, 26, 26, C)
# # - If already (N, 26, 26, C): leave as is
# if images.ndim == 3:
#     # (N, H, W) → (N, H, W, 1)
#     images = images[..., np.newaxis]
# elif images.ndim == 4 and images.shape[1] in (1, 3):
#     # (N, C, H, W) → (N, H, W, C)
#     images = np.transpose(images, (0, 2, 3, 1))

# print("Images shape after reshape:", images.shape)

# # Normalize to [0, 1]
# images = images / 255.0

# # Encode string labels to integer class indices
# label_encoder = LabelEncoder()
# labels = label_encoder.fit_transform(labels_str)  # ints [0..num_classes-1]
# num_classes = len(label_encoder.classes_)
# print("Classes:", label_encoder.classes_)

# # ---------------------------
# # 3. Train / test split
# # ---------------------------
# X_train, X_test, y_train, y_test = train_test_split(
#     images,
#     labels,
#     test_size=0.1,          # smaller test size to keep more rare-class data for training
#     random_state=42,
#     stratify=labels,
# )

# print("Train shape:", X_train.shape, y_train.shape)
# print("Test shape:", X_test.shape, y_test.shape)

# # ---------------------------
# # 4. Rebalance the training data (oversample defects, limit 'none')
# # ---------------------------

# classes = label_encoder.classes_
# # Find index of 'none' class if it exists
# none_class_idx_arr = np.where(classes == "none")[0]
# none_class_idx = int(none_class_idx_arr[0]) if len(none_class_idx_arr) > 0 else None

# # Collect indices per class in y_train
# indices_by_class = {}
# for c in np.unique(y_train):
#     indices_by_class[c] = np.where(y_train == c)[0]

# # Define defect classes as everything except 'none'
# if none_class_idx is not None:
#     defect_classes = [c for c in indices_by_class.keys() if c != none_class_idx]
# else:
#     defect_classes = list(indices_by_class.keys())

# # If there are no defect classes for some reason, skip balancing
# if len(defect_classes) == 0:
#     print("No defect classes found; skipping balancing.")
#     X_train_balanced = X_train
#     y_train_balanced = y_train
# else:
#     # Compute target count: max count among defect classes, capped at 1000
#     defect_counts = [len(indices_by_class[c]) for c in defect_classes]
#     target_defect_count = min(max(defect_counts), 1000)
#     print("Target samples per defect class:", target_defect_count)

#     X_train_balanced_list = []
#     y_train_balanced_list = []

#     # Oversample each defect class to target_defect_count
#     for c in defect_classes:
#         idx = indices_by_class[c]
#         # sample with replacement to reach target_defect_count
#         sampled_idx = np.random.choice(idx, size=target_defect_count, replace=True)
#         X_train_balanced_list.append(X_train[sampled_idx])
#         y_train_balanced_list.append(y_train[sampled_idx])

#     # Handle 'none' class: keep it, but limit to 2x target_defect_count
#     if none_class_idx is not None:
#         none_idx = indices_by_class[none_class_idx]
#         target_none_count = min(len(none_idx), 2 * target_defect_count)
#         sampled_none_idx = np.random.choice(none_idx, size=target_none_count, replace=False)
#         X_train_balanced_list.append(X_train[sampled_none_idx])
#         y_train_balanced_list.append(y_train[sampled_none_idx])

#     # Concatenate and shuffle
#     X_train_balanced = np.concatenate(X_train_balanced_list, axis=0)
#     y_train_balanced = np.concatenate(y_train_balanced_list, axis=0)

#     perm = np.random.permutation(len(X_train_balanced))
#     X_train_balanced = X_train_balanced[perm]
#     y_train_balanced = y_train_balanced[perm]

#     print("Original train shape:", X_train.shape, y_train.shape)
#     print("Balanced train shape:", X_train_balanced.shape, y_train_balanced.shape)

# # ---------------------------
# # 5. Build the CNN model (with light augmentation)
# # ---------------------------

# input_shape = X_train.shape[1:]  # (26, 26, C)

# data_augmentation = tf.keras.Sequential([
#     layers.RandomFlip("horizontal_and_vertical"),
#     layers.RandomRotation(0.25),
# ])

# model = models.Sequential([
#     layers.Input(shape=input_shape),
#     data_augmentation,
#     layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
#     layers.MaxPooling2D((2, 2)),

#     layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
#     layers.MaxPooling2D((2, 2)),

#     layers.Flatten(),
#     layers.Dense(128, activation="relu"),
#     layers.Dropout(0.5),
#     layers.Dense(num_classes, activation="softmax"),
# ])

# model.compile(
#     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
#     loss="sparse_categorical_crossentropy",
#     metrics=["accuracy"],
# )

# model.summary()

# # ---------------------------
# # 6. Train the model on the balanced data
# # ---------------------------

# history = model.fit(
#     X_train_balanced,
#     y_train_balanced,
#     validation_split=0.2,   # 20% of *balanced* training as validation
#     epochs=20,
#     batch_size=64,
#     verbose=1,
# )

# # ---------------------------
# # 7. Evaluate on the (unchanged) test set
# # ---------------------------

# test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
# print(f"\nTest accuracy: {test_acc:.4f}")

# y_prob = model.predict(X_test, verbose=0)
# y_pred = np.argmax(y_prob, axis=1)

# cm = confusion_matrix(y_test, y_pred)
# print("\nConfusion Matrix:")
# print(cm)

# print("\nClassification Report:")
# print(classification_report(
#     y_test,
#     y_pred,
#     target_names=label_encoder.classes_,
#     zero_division=0,  # avoid undefined metric warnings
# ))


# model.compile(
#     optimizer="adam",
#     loss="sparse_categorical_crossentropy",  # integer labels
#     metrics=["accuracy"],
# )

# model.summary()

# # ---------------------------
# # 5. Train the model
# # ---------------------------
# history = model.fit(
#     X_train,
#     y_train,
#     validation_split=0.2,
#     epochs=20,
#     batch_size=64,
#     verbose=1,
# )

# # ---------------------------
# # 6. Evaluate on the test set
# # ---------------------------
# test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
# print(f"\nTest accuracy: {test_acc:.4f}")

# # ---------------------------
# # 7. Confusion matrix & classification report
# # ---------------------------
# y_prob = model.predict(X_test, verbose=0)
# y_pred = np.argmax(y_prob, axis=1)

# cm = confusion_matrix(y_test, y_pred)
# print("\nConfusion Matrix:")
# print(cm)

# print("\nClassification Report:")
# print(classification_report(
#     y_test,
#     y_pred,
#     target_names=label_encoder.classes_
# ))


# cm = confusion_matrix(y_test, y_pred)
# print("\nConfusion Matrix:")
# print(cm)