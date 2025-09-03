import os
import cv2
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

def extract_features(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Edge count
    edges = cv2.Canny(gray, 100, 200)
    edge_count = np.sum(edges > 0)

    # 2. Color features (mean + std of RGB channels)
    mean_color = np.mean(img, axis=(0, 1))  # [B, G, R]
    std_color = np.std(img, axis=(0, 1))

    # 3. Texture feature (variance of Laplacian = sharpness)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Combine all into feature vector
    features = [
        edge_count,
        mean_color[0], mean_color[1], mean_color[2],  # mean BGR
        std_color[0], std_color[1], std_color[2],     # std BGR
        lap_var
    ]
    return features

# Load dataset
X, y = [], []

for label, folder in enumerate(["good", "defective"]):  # 0 = good, 1 = defective
    folder_path = os.path.join("dataset", folder)
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
            filepath = os.path.join(folder_path, filename)
            features = extract_features(filepath)
            X.append(features)
            y.append(label)

X = np.array(X)
y = np.array(y)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression(max_iter=500)  # increased iterations for convergence
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")

# Evaluate model
y_pred = model.predict(X_test)

print("\n🔹 Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Good", "Defective"]))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Good", "Defective"])
ax.set_yticklabels(["Good", "Defective"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

# Label cells
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="red")

plt.colorbar(im)
plt.show()


