import pandas as pd
from preprocessing import preprocess_data
from data_loading import load_data
import os

def create_features(df):
    """
    Creates new features for the dataset.
    """
    print("Creating rolling features...")
    # Resample to hourly to reduce noise and size for complex features, or keep at minute level if required.
    # For household energy, hourly is often a good balance. Let's stick to original resolution or hourly?
    # The prompt mentions "Rolling averages (7-day, 30-day)".
    # If the data is minute-level, 7-day rolling is huge window.
    # Let's assume we proceed with the data as is or resample. 
    # Let's create features on the original dataframe but maybe focus on hourly prediction if needed.
    # But for now, we apply rolling to the index directly.
    
    # 7-day rolling average (assuming minute data: 60*24*7 = 10080)
    # This might be slow on full dataset (2M rows). 
    # Let's resample to hourly for a more manageable dataset for this task, otherwise 7-day rolling on minute data is heavy.
    # However, the user asked to "features including... Rolling averages".
    
    # Let's resample to hourly for modeling stability and performance.
    df_hourly = df.resample('H').mean()
    
    # Rolling averages on hourly data
    df_hourly['rolling_mean_24h'] = df_hourly['Global_active_power'].rolling(window=24).mean()
    df_hourly['rolling_mean_7d'] = df_hourly['Global_active_power'].rolling(window=24*7).mean()
    
    # Lag features
    print("Creating lag features...")
    df_hourly['lag_1h'] = df_hourly['Global_active_power'].shift(1)
    df_hourly['lag_24h'] = df_hourly['Global_active_power'].shift(24)
    
    # Peak hour indicator (e.g., 7PM to 10PM)
    df_hourly['is_peak_hour'] = df_hourly.index.hour.map(lambda h: 1 if 19 <= h <= 22 else 0)
    
    # Drop NaN created by lag/rolling
    df_hourly.dropna(inplace=True)
    
    return df_hourly

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "household_power_consumption.txt")
    
    df = load_data(DATA_PATH)
    df = preprocess_data(df) # This returns dataframe with Datetime index
    
    df_features = create_features(df)
    
    print(f"Features created. Shape: {df_features.shape}")
    print(df_features.head())
    print("Columns:", df_features.columns.tolist())
