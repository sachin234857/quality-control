import os
import cv2
import numpy as np
import pickle
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

def analyze_product(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    edges = cv2.Canny(img, 100, 200)
    edge_count = np.sum(edges > 0)

    prediction = model.predict([[edge_count]])[0]

    processed_path = os.path.join(app.config['UPLOAD_FOLDER'], "processed.jpg")
    cv2.imwrite(processed_path, edges)

    return "processed.jpg", "Defective" if prediction == 1 else "Good"

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        processed_file, status = analyze_product(filepath)

        return render_template("result.html",
                               original=filename,
                               processed=processed_file,
                               status=status)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

