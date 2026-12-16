import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Confusion Matrix saved by main.py
# Rows = True Labels, Columns = Predicted Labels
cm = pd.read_csv("confusion_matrix.csv", index_col=0)
cm_data = cm.values

# 2. Class Names
classes = list(cm.columns)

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