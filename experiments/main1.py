import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
import tensorflow as tf
from tensorflow.keras import layers, models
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

# --- FIX 1: Downsample the Majority Class ('none') ---
# We separate the majority class from the rest
df_none = df[df["labels"] == "none"]
df_defects = df[df["labels"] != "none"]

# Downsample 'none' to match a reasonable number (e.g., 600)
# This keeps 'none' as the majority, but not by a 100x margin.
df_none_downsampled = resample(
    df_none, 
    replace=False, 
    n_samples=600, 
    random_state=42
)

# Recombine
df_balanced = pd.concat([df_none_downsampled, df_defects])
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"New Class Distribution:\n{df_balanced['labels'].value_counts()}")

# Stack images
images = np.stack(df_balanced["images"].values)
labels_str = df_balanced["labels"].values

# ---------------------------
# 2. Preprocess
# ---------------------------
if images.ndim == 4 and images.shape[1] in (1, 3):
    images = np.transpose(images, (0, 2, 3, 1))

# --- FIX 2: Smart Normalization ---
# Check max value. If max is <= 2 (likely mapped data), don't divide by 255.
if images.max() > 2:
    print("Normalizing pixel values (div 255)...")
    images = images.astype("float32") / 255.0
else:
    print("Data appears discrete (0,1,2). Skipping div 255.")
    images = images.astype("float32") 

# Encode labels
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels_str)
num_classes = len(label_encoder.classes_)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

# ---------------------------
# 3. Build Model with Augmentation
# ---------------------------
# 
# We add an augmentation layer directly into the model to help with the 
# classes that have very few examples (like 'Near-full')

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
])

model = models.Sequential([
    layers.Input(shape=(26, 26, 3)),
    
    # Apply augmentation only during training
    data_augmentation,
    
    layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    layers.MaxPooling2D((2, 2)),
    
    # Added BatchNormalization to help stabilize weights
    layers.BatchNormalization(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------
# 4. Train
# ---------------------------
# We REMOVED class_weight. Since we downsampled 'none', 
# the imbalance is manageable by the optimizer now.
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=30,  # Increased epochs since we have augmentation
    batch_size=32, # Smaller batch size for smaller dataset
    verbose=1,
)

# Evaluation
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")

y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)