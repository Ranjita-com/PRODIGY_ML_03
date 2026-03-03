import os
import cv2
import numpy as np
import joblib
from flask import Flask, request, render_template, url_for
from werkzeug.utils import secure_filename

app = Flask(__name__)

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'svm_cat_dog_model.joblib')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
IMG_SIZE = 100

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Load Model ---
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
else:
    model = None
    print(f"Error: Model not found at {MODEL_PATH}. Run main.py first.")

def preprocess_image(image_path):
    """
    Preprocesses the image exactly like the training script.
    """
    try:
        # Load in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        
        # Resize
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Flatten and Normalize
        flattened = img_resized.flatten()
        normalized = flattened / 255.0
        
        return np.array([normalized])
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_url = None
    error = None

    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error="No file part")
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error="No selected file")

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            image_url = url_for('static', filename=f'uploads/{filename}')
            
            if model:
                features = preprocess_image(filepath)
                if features is not None:
                    pred_idx = model.predict(features)[0]
                    prediction = "Dog" if pred_idx == 1 else "Cat"
                else:
                    error = "Could not process image."
            else:
                error = "Model not loaded."

    return render_template('index.html', prediction=prediction, image_url=image_url, error=error)

if __name__ == '__main__':
    app.run(debug=True)