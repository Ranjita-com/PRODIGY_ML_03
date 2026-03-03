import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# --- Configuration (must match training configuration) ---
IMG_SIZE = 100 
MODEL_PATH = 'svm_cat_dog_model.joblib'

def preprocess_image(image_path):
    """
    Loads and preprocesses a single image for prediction.
    This preprocessing must be identical to the steps in data_loader.py.
    
    Returns:
        A tuple of (feature_vector, display_image) or (None, None) on failure.
    """
    try:
        # Load image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not read image at {image_path}")
            return None, None

        # Keep a copy of the resized image for display before flattening
        display_img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Flatten the 2D image into a 1D feature vector
        flattened_features = display_img.flatten()

        # Normalize pixel values to the range [0, 1]
        normalized_features = flattened_features / 255.0

        # Reshape for a single sample prediction (scikit-learn expects a 2D array)
        final_features = np.array([normalized_features])

        return final_features, display_img
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None, None

def predict_single_image(image_path):
    """
    Loads the trained model and predicts the class of a single image.
    """
    # Get the absolute path for a clearer error message
    model_abs_path = os.path.abspath(MODEL_PATH)
    if not os.path.exists(model_abs_path):
        print(f"Error: Model file not found at '{model_abs_path}'")
        print("Please run main.py first to train and save the model.")
        return
    
    model = joblib.load(model_abs_path)
    
    features, display_img = preprocess_image(image_path)
    if features is None:
        return

    prediction = model.predict(features)
    label_map = {0: 'Cat', 1: 'Dog'}
    predicted_class = label_map[prediction[0]]

    print(f"Prediction for '{os.path.basename(image_path)}': {predicted_class}")

    # Display the image with the prediction in a panel
    plt.imshow(display_img, cmap='gray')
    plt.title(f"Prediction: {predicted_class}", fontsize=16)
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    Tk().withdraw() # Keep the root tkinter window from appearing
    image_file_path = askopenfilename(title="Select a Cat or Dog image")

    if image_file_path:
        predict_single_image(image_file_path)
    else:
        print("No file selected. Exiting.")