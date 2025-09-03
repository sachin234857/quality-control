import cv2
import numpy as np
import os
import random

# Create folders
os.makedirs("dataset/good", exist_ok=True)
os.makedirs("dataset/defective", exist_ok=True)

def generate_good_image(path, idx):
    """Generate a clean product image (green rectangle)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255  # white background
    cv2.rectangle(img, (20, 20), (80, 80), (0, 200, 0), -1)  # green product
    cv2.imwrite(os.path.join(path, f"good_{idx}.png"), img)

def add_scratches(img):
    for _ in range(random.randint(1, 3)):
        x1, y1 = random.randint(20, 80), random.randint(20, 80)
        x2, y2 = random.randint(20, 80), random.randint(20, 80)
        cv2.line(img, (x1, y1), (x2, y2), (50, 50, 50), 2)
    return img

def add_cracks(img):
    pts = np.array([[20, 50], [40, 45], [60, 55], [80, 50]], np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(img, [pts], False, (0, 0, 0), 2)
    return img

def add_blur(img):
    return cv2.GaussianBlur(img, (7, 7), 0)

def add_fading(img):
    mask = np.zeros_like(img, dtype=np.uint8)
    cv2.circle(mask, (50, 50), 20, (100, 100, 100), -1)
    return cv2.addWeighted(img, 0.8, mask, 0.2, 0)

def add_noise(img):
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)

def generate_defective_image(path, idx):
    """Generate a defective product with random issues."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (80, 80), (0, 200, 0), -1)

    defect_type = random.choice(["scratch", "crack", "blur", "fading", "noise"])

    if defect_type == "scratch":
        img = add_scratches(img)
    elif defect_type == "crack":
        img = add_cracks(img)
    elif defect_type == "blur":
        img = add_blur(img)
    elif defect_type == "fading":
        img = add_fading(img)
    elif defect_type == "noise":
        img = add_noise(img)

    cv2.imwrite(os.path.join(path, f"def_{idx}.png"), img)

# Generate dataset
for i in range(100):  # 100 good + 100 defective
    generate_good_image("dataset/good", i)
    generate_defective_image("dataset/defective", i)

print("✅ Realistic dataset created in 'dataset/'")
