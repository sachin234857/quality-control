import pickle
import cv2
import sys
import numpy as np

# --- Feature extraction (same as in train.py) ---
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

    # Combine into feature vector
    features = [
        edge_count,
        mean_color[0], mean_color[1], mean_color[2],
        std_color[0], std_color[1], std_color[2],
        lap_var
    ]
    return np.array(features)

# --- Load trained model ---
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# --- Pick test image ---
if len(sys.argv) < 2:
    image_path = "dataset/good/good_0.png"  # default test image
else:
    image_path = sys.argv[1]

# --- Extract features ---
features = extract_features(image_path).reshape(1, -1)

# --- Predict ---
prediction = model.predict(features)[0]

print(f"Image: {image_path}")
print("Prediction:", "Good" if prediction == 0 else "Defective")


