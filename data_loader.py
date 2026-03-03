
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# --- Configuration ---
# NOTE: This path is relative to where main.py is executed (i.e., the project root)
DATASET_PATH = 'data/train' 
IMG_SIZE = 100 

def load_and_preprocess_data():
    """
    Loads images from the dataset path, preprocesses them, and splits the data.
    
    Returns:
        tuple: X_train, X_test, y_train, y_test (numpy arrays)
    """
    features = []
    labels = []

    print(f"Starting data processing from: {DATASET_PATH}...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Data path not found: {DATASET_PATH}. Please check the directory structure.")

    for image_file in os.listdir(DATASET_PATH):
        # 1. Determine the label (0 for Cat, 1 for Dog)
        if image_file.startswith('cat.'):
            label = 0  
        elif image_file.startswith('dog.'):
            label = 1  
        else:
            continue

        image_path = os.path.join(DATASET_PATH, image_file)
        
        try:
            # 2. Load and Preprocess Image
            # Load in grayscale (IMREAD_GRAYSCALE) to reduce feature size significantly
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) 
            
            # Skip if image loading failed
            if img is None:
                print(f"Warning: Could not read image file {image_file}")
                continue

            # Resize to a fixed size (IMG_SIZE x IMG_SIZE)
            img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            # 3. Feature Extraction
            # Flatten the 2D image into a 1D feature vector (IMG_SIZE * IMG_SIZE elements)
            flattened_features = img_resized.flatten()
            
            features.append(flattened_features)
            labels.append(label)
            
        except Exception as e:
            print(f"Error processing image {image_file}: {e}")

    print(f"Finished processing. Found {len(features)} images.")

    # 4. Data Preparation and Normalization
    if not features:
        print("No images were processed. Check your data folder.")
        return None, None, None, None
        
    X = np.array(features)
    y = np.array(labels)

    # Normalize pixel values (0-255) to range [0, 1]
    X = X / 255.0

    # 5. Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Dataset split: Train={len(X_train)}, Test={len(X_test)}")
    return X_train, X_test, y_train, y_test