import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Define the Confusion Matrix Data
# Rows = True Labels, Columns = Predicted Labels
cm_data = np.array([
    [26,  0,  0,  2,  0,  0,  0,  2], # Center
    [ 0, 24,  2,  8,  0,  2,  0,  8], # Edge-Loc
    [ 0,  0, 29,  0,  0,  0,  0,  1], # Edge-Ring
    [ 4,  3,  0, 29,  0,  3,  6,  0], # Loc
    [ 0,  0,  0,  0, 20, 10,  0,  0], # Near-full
    [ 0,  0,  0,  0,  0, 30,  0,  0], # Random
    [ 1,  0,  0,  4,  0,  0, 19,  6], # Scratch
    [ 0,  0,  0,  0,  0,  0,  1, 89]  # None
])

# 2. Define Class Names
classes = ['Center', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-full', 'Random', 'Scratch', 'None']

# 3. Plot the Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm_data, 
    annot=True,         # Show numbers in cells
    fmt='d',            # Integer formatting
    cmap='Blues',       # Color map
    xticklabels=classes, 
    yticklabels=classes,
    linewidths=.5,      # Small gap between cells
    cbar=False          # Turn off color bar to save space
)

plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()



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