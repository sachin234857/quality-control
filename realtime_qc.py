import cv2
import pickle
import numpy as np

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Feature extraction function (same as in train.py)
def extract_features_from_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. Edge count
    edges = cv2.Canny(gray, 100, 200)
    edge_count = np.sum(edges > 0)

    # 2. Color features (mean + std of RGB channels)
    mean_color = np.mean(frame, axis=(0, 1))  # [B, G, R]
    std_color = np.std(frame, axis=(0, 1))

    # 3. Texture (variance of Laplacian)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    features = [
        edge_count,
        mean_color[0], mean_color[1], mean_color[2],
        std_color[0], std_color[1], std_color[2],
        lap_var
    ]
    return np.array(features).reshape(1, -1)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Extract features & predict
    features = extract_features_from_frame(frame)
    prediction = model.predict(features)[0]

    label = "GOOD ✅" if prediction == 0 else "DEFECTIVE ❌"

    # Show label on video
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 255, 0) if prediction == 0 else (0, 0, 255), 3)

    cv2.imshow("Real-time Quality Control", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
