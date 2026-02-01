import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from data_loading import load_data

def preprocess_data(df):
    """
    Cleans and preprocesses the data.
    """
    # Combine Date and Time into a single datetime column
    print("Parsing datetime...")
    df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H:%M:%S')
    df.set_index('Datetime', inplace=True)
    
    # Drop original Date and Time columns
    df.drop(['Date', 'Time'], axis=1, inplace=True)
    
    # Convert columns to numeric (handling any remaining non-numeric issues)
    cols_to_numeric = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                       'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    
    for col in cols_to_numeric:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Handle missing values
    # For time series, forward fill is often appropriate, or interpolation
    print("Handling missing values...")
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True) # For any potential leading NaNs
    
    # Extract temporal features
    print("Extracting temporal features...")
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month
    df['weekday'] = df.index.weekday
    df['year'] = df.index.year
    
    return df

def scale_features(df, target_col='Global_active_power'):
    print("Scaling features...")
    scaler = StandardScaler()
    # Scale everything except target? 
    # Usually we scale everything for Neural Networks, but for RF/GBM it's not strictly necessary.
    # We will scale numeric features for consistency, but keep target as is for interpretability of error metrics.
    # Or we can scale inputs only.
    
    features_to_scale = [c for c in df.columns if c != target_col and c not in ['hour', 'day', 'month', 'weekday', 'year']]
    
    if features_to_scale:
        df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
        
    return df, scaler

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "household_power_consumption.txt")
    
    df = load_data(DATA_PATH)
    clean_df = preprocess_data(df)
    
    print(f"Data preprocessed. Shape: {clean_df.shape}")
    print(clean_df.head())
    
    # Optional: Save processed data
    # clean_df.to_csv(os.path.join(SCRIPT_DIR, "..", "data", "processed_data.csv"))
