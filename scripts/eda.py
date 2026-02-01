import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from data_loading import load_data

def plot_distributions(df, output_dir):
    """Plots distributions of numerical features."""
    numerical_cols = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                      'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
    
    for col in numerical_cols:
        plt.figure(figsize=(10, 6))
        sns.histplot(df[col].dropna(), kde=True, bins=50)
        plt.title(f'Distribution of {col}')
        plt.savefig(os.path.join(output_dir, f'distribution_{col}.png'))
        plt.close()

def plot_correlation_heatmap(df, output_dir):
    """Plots correlation heatmap."""
    plt.figure(figsize=(12, 10))
    numerical_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numerical_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()

def plot_time_series(df, output_dir):
    """Plots time series of Global Active Power."""
    # Ensure Date/Time are parsed for this plot
    # Ideally should be done in preprocessing, but for EDA we might need a quick parse or assume index
    # Here we will try to parse if 'Date' and 'Time' columns exist
    
    temp_df = df.copy()
    try:
        temp_df['dt'] = pd.to_datetime(temp_df['Date'] + ' ' + temp_df['Time'], format='%d/%m/%Y %H:%M:%S')
        temp_df.set_index('dt', inplace=True)
        
        # Resample to daily average for clearer plot
        daily_df = temp_df['Global_active_power'].resample('D').mean()
        
        plt.figure(figsize=(15, 6))
        plt.plot(daily_df.index, daily_df.values)
        plt.title('Daily Average Global Active Power Over Time')
        plt.xlabel('Date')
        plt.ylabel('Global Active Power (kW)')
        plt.savefig(os.path.join(output_dir, 'time_series_global_active_power.png'))
        plt.close()
    except Exception as e:
        print(f"Skipping time series plot due to parsing error: {e}")

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "household_power_consumption.txt")
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "visualizations", "plots")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df = load_data(DATA_PATH)
    
    # Basic data cleaning for plotting (handling non-numeric that might be read as object)
    # The load_data handles '?' as NaN, but columns might still be object if mixed
    # We force convert to numeric
    cols_to_numeric = ['Global_active_power', 'Global_reactive_power', 'Voltage', 
                       'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']
                       
    for col in cols_to_numeric:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    print("Generating distribution plots...")
    plot_distributions(df, OUTPUT_DIR)
    
    print("Generating correlation heatmap...")
    plot_correlation_heatmap(df, OUTPUT_DIR)
    
    print("Generating time series plot...")
    plot_time_series(df, OUTPUT_DIR)
    
    print(f"EDA completed. Plots saved to {OUTPUT_DIR}")
