import pandas as pd
import os

def load_data(filepath):
    """
    Loads the household power consumption dataset.
    Args:
        filepath (str): Path to the dataset file.
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found at {filepath}")
    
    # Dataset uses ';' as separator and has '?' for missing values
    df = pd.read_csv(filepath, sep=';', na_values=['?'], low_memory=False)
    
    print(f"Dataset loaded successfully with shape: {df.shape}")
    print("Columns:", df.columns.tolist())
    print("\nData Types:\n", df.dtypes)
    
    return df

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "household_power_consumption.txt")
    try:
        df = load_data(DATA_PATH)
        print("\nMissing Values:\n", df.isnull().sum())
    except Exception as e:
        print(f"Error loading data: {e}")
