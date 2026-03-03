import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

def train_and_evaluate_model(X_train, X_test, y_train, y_test):
    """
    Trains the SVM model and evaluates its performance on the test set.

    Args:
        X_train, X_test, y_train, y_test: Training and testing data/labels.
    """
    print("\n--- Starting SVM Model Training ---")

    # Define parameter range for GridSearch to find the best model
    param_grid = {
        'C': [0.1, 1, 10, 100], 
        'gamma': ['scale', 0.1, 0.01, 0.001],
        'kernel': ['rbf']
    }

    print("Tuning hyperparameters with GridSearchCV (this may take a moment)...")
    grid = GridSearchCV(SVC(), param_grid, refit=True, verbose=2, cv=3)
    grid.fit(X_train, y_train)
    # Check if we have enough data for Cross-Validation (needs at least 2 samples per class for cv=2)
    unique, counts = np.unique(y_train, return_counts=True)
    min_samples = counts.min() if len(counts) > 0 else 0

    if min_samples < 2:
        print(f"Warning: Not enough data for Cross-Validation (min samples per class: {min_samples}). Training simple model instead.")
        model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
        model.fit(X_train, y_train)
    else:
        # Adjust cv folds: use 3, or fewer if we have very few samples (e.g., 2 samples -> cv=2)
        cv_folds = min(3, min_samples)
        print(f"Tuning hyperparameters with GridSearchCV (cv={cv_folds})...")
        grid = GridSearchCV(SVC(), param_grid, refit=True, verbose=2, cv=cv_folds)
        grid.fit(X_train, y_train)
        
        print(f"Best Parameters found: {grid.best_params_}")
        model = grid.best_estimator_
    
    print(f"Best Parameters found: {grid.best_params_}")
    model = grid.best_estimator_
    
    # Save the trained model to a file for later use
    model_filename = 'svm_cat_dog_model.joblib'
    joblib.dump(model, model_filename)
    print(f"Model saved to {model_filename}")
    
    print("SVM Model training complete.")
    
    # --- Evaluation ---
    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test)

    # Classification Report
    print("\n## Classification Report 📊")
    # Target names map the labels (0, 1) to meaningful class names (Cat, Dog)
    print(classification_report(y_test, y_pred, target_names=['Cat (0)', 'Dog (1)']))

    # Confusion Matrix
    print("\n## Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Visualize the Confusion Matrix 
    plt.figure(figsize=(6, 4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Cat', 'Dog'])
    plt.yticks(tick_marks, ['Cat', 'Dog'])
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    # Save the plot to a file before showing it
    plt.savefig('confusion_matrix.png')
    plt.show()

    # --- Visualize Sample Predictions ---
    print("\n--- Visualizing Sample Predictions ---")
    # Plot the first 5 test images with their predicted and actual labels
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    
    # Calculate image side length (assuming square images) from feature vector size
    img_side = int(np.sqrt(X_test.shape[1]))

    for i, ax in enumerate(axes):
        ax.axis('off') # Hide axis lines
        if i < len(X_test):
            # Reshape the flattened 1D array back to 2D image
            image = X_test[i].reshape(img_side, img_side)
            
            # Determine label names
            pred_label = "Dog" if y_pred[i] == 1 else "Cat"
            true_label = "Dog" if y_test[i] == 1 else "Cat"
            
            # Color code title: Green if correct, Red if wrong
            color = 'green' if pred_label == true_label else 'red'
            
            ax.imshow(image, cmap='gray')
            ax.set_title(f"Pred: {pred_label}\nTrue: {true_label}", color=color)
            
    plt.tight_layout()
    plt.show()

    # Return the trained model (optional, for later use)
    return model