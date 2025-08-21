<<<<<<< HEAD
# timeseries
=======
# 🚀 Time Series Analysis Sandbox

A complete, interactive web application for time series analysis built with Streamlit. This app serves as your sandbox for exploring time series data with a comprehensive workflow.

## ✨ Features

- **📊 Interactive Visualization**: Beautiful Plotly charts with zoom, pan, and hover
- **📁 File Upload**: Support for CSV and Excel files with auto-detection
- **📋 Column Selection**: Auto-detect and manually select date and value columns
- **📉 ADF Stationarity Testing**: Complete Augmented Dickey-Fuller test results
- **🔄 Differencing**: Apply first-order differencing to make series stationary
- **⚙️ ARIMA Hyperparameter Search**: Grid search for optimal (p,d,q) parameters
- **🔮 Forecasting**: Generate forecasts with confidence intervals
- **📊 Model Diagnostics**: Residual analysis and model performance metrics
- **⬇️ Download Results**: Export forecasts and reports as CSV files

## 🛠️ Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the app:**
```bash
   streamlit run main.py
   ```

3. **Open your browser:**
   The app will automatically open at `http://localhost:8501`

## 📖 How to Use

### 1. **Data Upload**
- Choose a CSV or Excel file from the sidebar
- The app automatically detects date and value columns
- You can manually select columns if multiple are detected

### 2. **Analysis Workflow**
The app follows a logical workflow with these steps:

#### 📊 **Raw Graph**
- View your time series with interactive plots
- See data statistics and preview
- Understand your data structure

#### 🔍 **ADF Test**
- Run Augmented Dickey-Fuller test
- Check if your series is stationary
- View test statistics and critical values
- Get clear interpretation of results

#### 📉 **Differencing**
- Apply first-order differencing if series is non-stationary
- View differenced series plot
- See basic statistics of differenced data

#### 🔍 **ADF After Differencing**
- Re-run ADF test on differenced series
- Compare before/after results
- Confirm stationarity for ARIMA modeling

#### ⚙️ **ARIMA Model**
- Configure hyperparameter search ranges
- Run grid search for optimal (p,d,q) parameters
- View best models by AIC and BIC
- Fit best model and generate forecasts
- Download results for further analysis

## 📊 Data Format

Your data should have:
- **Date Column**: Column containing dates (auto-detected)
- **Value Column**: Column containing numeric values (auto-detected)

Example CSV format:
```csv
date,value
2020-01-01,100.5
2020-01-02,102.3
2020-01-03,98.7
```

## 🔍 What You'll Get

- **ADF Test Results**: p-value, statistic, critical values, stationarity conclusion
- **Optimal ARIMA Parameters**: Best (p,d,q) values from grid search
- **Model Performance**: AIC, BIC metrics
- **Forecasts**: Future predictions with confidence intervals
- **Interactive Plots**: Zoomable, pannable visualizations
- **Downloadable Results**: CSV exports of all analysis

## 🎯 Perfect For

- **Data Scientists**: Quick time series analysis and modeling
- **Researchers**: Statistical testing and forecasting
- **Students**: Learning time series analysis concepts
- **Business Analysts**: Sales forecasting and trend analysis
- **Anyone**: Who needs to analyze time-based data

## 🚀 Quick Start

```bash
# Install requirements
pip install -r requirements.txt

# Run the app
streamlit run main.py

# Open browser at http://localhost:8501
# Upload your data and start analyzing!
```

## 📝 Requirements

- Python 3.8+
- Streamlit
- Pandas
- NumPy
- Plotly
- Statsmodels
- Scikit-learn

## 🆘 Troubleshooting

- **Port already in use**: The app will automatically find an available port
- **Missing packages**: Run `pip install -r requirements.txt`
- **File upload issues**: Ensure your file is CSV or Excel format
- **Memory errors**: Try with smaller datasets first

## 🎉 Ready to Analyze!

Your time series analysis journey starts now! Upload your data and get professional-grade analysis results in minutes. The app guides you through each step of the process, making time series analysis accessible and intuitive.
>>>>>>> 59d13bb (Initial commit)
