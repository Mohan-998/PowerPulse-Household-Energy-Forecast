# PowerPulse: Household Energy Usage Forecast

## Project Overview
PowerPulse is a Machine Learning project designed to predict individual household electric power consumption. By leveraging historical usage data, this project aims to provide accurate forecasts and actionable insights to help reduce electricity bills and manage energy demand.

## Business Objective
1. **Predict** household energy consumption accurately.
2. **Identify** abnormal or peak usage patterns.
3. **Provide** actionable insights through visualization.

## Dataset
- **Source**: Individual Household Electric Power Consumption Data Set.
- **Attributes**: Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, 2, 3.

## Project Structure
```
powerpulse_project/
│── data/               # Dataset storage
│── notebooks/          # Jupyter Notebooks for analysis
│── scripts/            # Python scripts for pipeline
│   ├── data_loading.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── evaluation.py
│── visualizations/     # Generated plots
│── models/             # Saved trained models
│── requirements.txt    # Dependencies
│── README.md           # Project documentation
```

## Setup & Installation

1. **Clone the repository** (or navigate to project folder):
   ```bash
   cd powerpulse_project
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Placement**:
   Ensure `household_power_consumption.txt` is inside `data/`.

## Running the Project

### 1. Data Analysis (EDA)
Generate distribution and correlation plots:
```bash
python scripts/eda.py
```

### 2. Modeling Pipeline
Process data, train models, and evaluate:
```bash
python scripts/modeling.py
```
This will:
- Load and parse data
- Engineer features (Rolling means, Lags)
- Train Linear Regression, Random Forest, Gradient Boosting, and MLP
- Save models to `models/`
- Save results to `models/model_results.csv`

### 3. Evaluation
Generate specific evaluation plots:
```bash
python scripts/evaluation.py
```

### 4. Interactive Analysis
Open `notebooks/powerpulse_analysis.ipynb` in Jupyter Notebook/Lab.

## Results
Models are evaluated on RMSE, MAE, and R2. The best performing model (typically Random Forest or GBM) is selected for final deployment.

## Key Insights
- **Peak Usage**: Identified specific hours (e.g., 7 PM - 10 PM) with highest consumption.
- **Correlations**: `Global_intensity` and `Global_active_power` are highly correlated.
- **Seasonality**: Daily and weekly patterns are strong predictors.
