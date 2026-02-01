import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

def plot_feature_importance(model, feature_names, model_name, output_dir):
    """
    Plots feature importance for tree-based models.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.title(f'Feature Importance - {model_name}')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'feature_importance_{model_name.replace(" ", "_").lower()}.png'))
        plt.close()

def plot_predictions(y_test, y_pred, model_name, output_dir):
    """
    Plots Actual vs Predicted values.
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Actual vs Predicted - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'actual_vs_predicted_{model_name.replace(" ", "_").lower()}.png'))
    plt.close()
    
    # Residuals
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.title(f'Residual Distribution - {model_name}')
    plt.xlabel('Residuals')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'residuals_{model_name.replace(" ", "_").lower()}.png'))
    plt.close()

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "models")
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "visualizations", "plots")
    
    # Load model results (assuming modeling.py ran and we have models in memory or saved)
    # This script assumes models are saved in ../models
    
    # For demonstration, we load one model if available
    try:
        model_name = "random_forest"
        model_path = os.path.join(MODEL_DIR, f"{model_name}.pkl")
        
        if os.path.exists(model_path):
            print(f"Loading {model_name}...")
            model = joblib.load(model_path)
            
            # We also need X_test / y_test and feature names to plot
            # Ideally modeling.py should save X_test/y_test or we reload and split again
            # To keep it simple, we'll reload data here exactly as in modeling.py
            from data_loading import load_data
            from preprocessing import preprocess_data
            from feature_engineering import create_features
            from sklearn.model_selection import train_test_split
            
            DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "household_power_consumption.txt")
            df = load_data(DATA_PATH)
            df = preprocess_data(df)
            df_features = create_features(df)
            
            target = 'Global_active_power'
            features = [c for c in df_features.columns if c != target]
            
            X = df_features[features]
            y = df_features[target]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
            
            print("Generating plots...")
            plot_feature_importance(model, features, "Random Forest", OUTPUT_DIR)
            
            y_pred = model.predict(X_test)
            plot_predictions(y_test, y_pred, "Random Forest", OUTPUT_DIR)
            
            print("Evaluation plots generated.")
        else:
            print("Model not found. Run modeling.py first.")
            
    except Exception as e:
        print(f"Error in evaluation: {e}")
