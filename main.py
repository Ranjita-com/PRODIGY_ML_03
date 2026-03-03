from data_loader import load_and_preprocess_data
from model_trainer import train_and_evaluate_model

def main():
    """
    Main function to execute the Cats vs. Dogs SVM Classification project.
    """
    print("=== SVM Cats vs. Dogs Classification Project ===")

    # 1. Load, Preprocess, and Split Data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Check if data loading was successful
    if X_train is None:
        print("Exiting due to failed or empty data loading.")
        return

    # 2. Train and Evaluate the Model
    trained_model = train_and_evaluate_model(X_train, X_test, y_train, y_test)
    
    if trained_model:
        print("\nProject execution finished successfully.")

if __name__ == "__main__":
    main()