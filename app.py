#!/usr/bin/env python3
"""
Complete Interactive Time Series Analysis Web App
Built with Streamlit for easy visuals and interactivity
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
from pathlib import Path
import io
import base64
from datetime import datetime
import itertools
import random

# Statistical and Time Series libraries
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

# Machine Learning metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error

# Suppress warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Sandbox",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful interface
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin: 1.5rem 0;
        padding: 0.8rem;
        border-left: 5px solid #3498db;
        background: linear-gradient(90deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 0 10px 10px 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.2rem;
        border-radius: 15px;
        margin: 0.8rem 0;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .success-box {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.8rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.8rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.8rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
</style>
""", unsafe_allow_html=True)

class TimeSeriesAnalyzer:
    """Comprehensive Time Series Analysis Class"""
    
    def __init__(self):
        self.data = None
        self.date_column = None
        self.value_column = None
        self.time_series = None
        self.differenced_series = None
        self.best_arima_model = None
        self.results = {}
        
    def load_data(self, file):
        """Load and parse time series data"""
        try:
            if file.name.endswith('.csv'):
                self.data = pd.read_csv(file)
            else:
                self.data = pd.read_excel(file)
            
            return True, "Data loaded successfully"
            
        except Exception as e:
            return False, f"Error loading data: {str(e)}"
    
    def detect_columns(self):
        """Detect date and value columns"""
        # Auto-detect date column
        date_candidates = [col for col in self.data.columns if any(word in col.lower() 
                       for word in ['date', 'time', 'period', 'month', 'year'])]
        
        if date_candidates:
            self.date_column = date_candidates[0]
        else:
            # Try to convert first column to datetime
            for col in self.data.columns:
                try:
                    pd.to_datetime(self.data[col])
                    self.date_column = col
                    break
                except:
                    continue
        
        if self.date_column is None:
            return False, "Could not detect date column"
        
        # Parse date column
        self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])
        self.data = self.data.sort_values(self.date_column).reset_index(drop=True)
        
        # Auto-detect value column (last numeric column)
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            self.value_column = numeric_cols[-1]
        else:
            return False, "No numeric columns found"
        
        # Create time series
        self.time_series = pd.Series(
            self.data[self.value_column].values,
            index=self.data[self.date_column]
        ).dropna()
        
        return True, "Columns detected successfully"
    
    def run_adf_test(self, series):
        """Run Augmented Dickey-Fuller test"""
        try:
            adf_result = adfuller(series.dropna())
            return {
                'adf_statistic': adf_result[0],
                'p_value': adf_result[1],
                'critical_values': adf_result[4],
                'lags_used': adf_result[2],
                'observations': adf_result[3],
                'is_stationary': adf_result[1] <= 0.05
            }
        except Exception as e:
            return None
    
    def apply_differencing(self):
        """Apply first-order differencing"""
        try:
            self.differenced_series = self.time_series.diff().dropna()
            return True, "Differencing applied successfully"
        except Exception as e:
            return False, f"Error applying differencing: {str(e)}"
    
    def grid_search_arima(self, max_p=5, max_d=3, max_q=5):
        """Grid search for ARIMA parameters"""
        st.info("🔍 Running Grid Search for ARIMA (p,d,q)...")
        
        series = self.time_series.dropna()
        best_aic = float('inf')
        best_bic = float('inf')
        best_model_aic = None
        best_model_bic = None
        best_params_aic = None
        best_params_bic = None
        
        # Progress bar
        total_combinations = (max_p + 1) * (max_d + 1) * (max_q + 1)
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        combinations_tested = 0
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(series, order=(p, d, q))
                        fitted_model = model.fit()
                        
                        # Track best AIC model
                        if fitted_model.aic < best_aic:
                            best_aic = fitted_model.aic
                            best_model_aic = fitted_model
                            best_params_aic = (p, d, q)
                        
                        # Track best BIC model
                        if fitted_model.bic < best_bic:
                            best_bic = fitted_model.bic
                            best_model_bic = fitted_model
                            best_params_bic = (p, d, q)
                        
                        combinations_tested += 1
                        progress = combinations_tested / total_combinations
                        progress_bar.progress(progress)
                        status_text.text(f"Testing ARIMA({p},{d},{q}) - {combinations_tested}/{total_combinations}")
                        
                    except:
                        combinations_tested += 1
                        progress = combinations_tested / total_combinations
                        progress_bar.progress(progress)
                        continue
        
        progress_bar.empty()
        status_text.empty()
        
        return {
            'best_aic_model': best_model_aic,
            'best_bic_model': best_model_bic,
            'best_params_aic': best_params_aic,
            'best_params_bic': best_params_bic,
            'best_aic': best_aic,
            'best_bic': best_bic
        }
    
    def random_search_arima(self, n_iterations=50, max_p=5, max_d=3, max_q=5):
        """Random search for ARIMA parameters"""
        st.info("🎲 Running Random Search for ARIMA (p,d,q)...")
        
        series = self.time_series.dropna()
        best_aic = float('inf')
        best_bic = float('inf')
        best_model_aic = None
        best_model_bic = None
        best_params_aic = None
        best_params_bic = None
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i in range(n_iterations):
            # Random parameters
            p = random.randint(0, max_p)
            d = random.randint(0, max_d)
            q = random.randint(0, max_q)
            
            try:
                model = ARIMA(series, order=(p, d, q))
                fitted_model = model.fit()
                
                # Track best AIC model
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_model_aic = fitted_model
                    best_params_aic = (p, d, q)
                
                # Track best BIC model
                if fitted_model.bic < best_bic:
                    best_bic = fitted_model.bic
                    best_model_bic = fitted_model
                    best_params_bic = (p, d, q)
                
                progress = (i + 1) / n_iterations
                progress_bar.progress(progress)
                status_text.text(f"Iteration {i+1}/{n_iterations} - Testing ARIMA({p},{d},{q})")
                
            except:
                progress = (i + 1) / n_iterations
                progress_bar.progress(progress)
                continue
        
        progress_bar.empty()
        status_text.empty()
        
        return {
            'best_aic_model': best_model_aic,
            'best_bic_model': best_model_bic,
            'best_params_aic': best_params_aic,
            'best_params_bic': best_params_bic,
            'best_aic': best_aic,
            'best_bic': best_bic
        }
    
    def fit_best_model(self, model_type='aic'):
        """Fit the best model based on AIC or BIC"""
        if model_type == 'aic':
            self.best_arima_model = self.results['grid_search']['best_aic_model']
            best_params = self.results['grid_search']['best_params_aic']
        else:
            self.best_arima_model = self.results['grid_search']['best_bic_model']
            best_params = self.results['grid_search']['best_params_bic']
        
        return best_params
    
    def generate_forecast(self, steps=12):
        """Generate forecast with confidence intervals"""
        if self.best_arima_model is None:
            return None
        
        try:
            forecast = self.best_arima_model.forecast(steps=steps)
            conf_int = self.best_arima_model.get_forecast(steps=steps).conf_int()
            
            return {
                'forecast': forecast,
                'confidence_intervals': conf_int,
                'steps': steps
            }
        except:
            return None
    
    def calculate_metrics(self):
        """Calculate model performance metrics"""
        if self.best_arima_model is None:
            return None
        
        try:
            # Get fitted values and residuals
            fitted_values = self.best_arima_model.fittedvalues
            residuals = self.best_arima_model.resid
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(self.time_series.dropna(), fitted_values))
            mae = mean_absolute_error(self.time_series.dropna(), fitted_values)
            mape = mean_absolute_percentage_error(self.time_series.dropna(), fitted_values)
            
            return {
                'rmse': rmse,
                'mae': mae,
                'mape': mape,
                'aic': self.best_arima_model.aic,
                'bic': self.best_arima_model.bic,
                'residuals': residuals,
                'fitted_values': fitted_values
            }
        except:
            return None

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Time Series Analysis Sandbox</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = TimeSeriesAnalyzer()
    
    analyzer = st.session_state.analyzer
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Controls & Navigation")
        
        # File upload
        st.subheader("📁 Data Upload")
        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=['csv', 'xlsx', 'xls']
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Load Data"):
                success, message = analyzer.load_data(uploaded_file)
                if success:
                    st.success(message)
                    st.session_state.data_loaded = True
                    
                    # Auto-detect columns
                    col_success, col_message = analyzer.detect_columns()
                    if col_success:
                        st.success(col_message)
                        st.session_state.columns_detected = True
                    else:
                        st.error(col_message)
                        st.session_state.columns_detected = False
                else:
                    st.error(message)
                    st.session_state.data_loaded = False
        
        # Column selection (if multiple detected)
        if hasattr(st.session_state, 'data_loaded') and st.session_state.data_loaded:
            st.subheader("📋 Column Selection")
            
            if hasattr(st.session_state, 'columns_detected') and st.session_state.columns_detected:
                # Date column selection
                date_cols = [col for col in analyzer.data.columns if analyzer.data[col].dtype == 'datetime64[ns]']
                if len(date_cols) > 1:
                    selected_date_col = st.selectbox("Select Date Column:", date_cols, index=0)
                    if selected_date_col != analyzer.date_column:
                        analyzer.date_column = selected_date_col
                        analyzer.time_series = pd.Series(
                            analyzer.data[analyzer.value_column].values,
                            index=analyzer.data[analyzer.date_column]
                        ).dropna()
                
                # Value column selection
                numeric_cols = analyzer.data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    selected_value_col = st.selectbox("Select Value Column:", numeric_cols, index=len(numeric_cols)-1)
                    if selected_value_col != analyzer.value_column:
                        analyzer.value_column = selected_value_col
                        analyzer.time_series = pd.Series(
                            analyzer.data[analyzer.value_column].values,
                            index=analyzer.data[analyzer.date_column]
                        ).dropna()
        
        # Analysis workflow navigation
        if hasattr(st.session_state, 'columns_detected') and st.session_state.columns_detected:
            st.subheader("🔍 Analysis Steps")
            
            # Step selection
            analysis_step = st.radio(
                "Choose Analysis Step:",
                ["📊 Raw Graph", "🔍 ADF Test", "📉 Differencing", "🔍 ADF After Differencing", "⚙️ ARIMA Model"],
                help="Select which analysis step to run"
            )
            
            # Analysis options
            if analysis_step == "⚙️ ARIMA Model":
                st.subheader("ARIMA Options")
                
                # Model selection criterion
                model_criterion = st.radio(
                    "Model Selection Criterion",
                    ["AIC", "BIC"],
                    help="AIC tends to select more complex models, BIC prefers simpler models"
                )
                
                # Hyperparameter search
                search_type = st.radio(
                    "Hyperparameter Search Type",
                    ["Grid Search", "Random Search", "Both"],
                    help="Grid Search tests all combinations, Random Search tests random combinations"
                )
                
                # Forecast steps
                forecast_steps = st.slider("Forecast Steps", 1, 50, 12)
    
    # Main content area
    if hasattr(st.session_state, 'columns_detected') and st.session_state.columns_detected:
        
        # Display selected step
        if analysis_step == "📊 Raw Graph":
            st.markdown('<h2 class="section-header">📊 Raw Time Series Visualization</h2>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Time series plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=analyzer.time_series.index,
                    y=analyzer.time_series.values,
                    mode='lines',
                    name='Time Series',
                    line=dict(color='#1f77b4', width=2)
                ))
                fig.update_layout(
                    title="Raw Time Series",
                    xaxis_title="Date",
                    yaxis_title="Value",
                    height=500,
                    showlegend=True,
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Data info
                st.subheader("📋 Data Information")
                st.write(f"**Shape:** {analyzer.data.shape}")
                st.write(f"**Date Range:** {analyzer.time_series.index.min().strftime('%Y-%m-%d')} to {analyzer.time_series.index.max().strftime('%Y-%m-%d')}")
                st.write(f"**Total Points:** {len(analyzer.time_series)}")
                st.write(f"**Mean:** {analyzer.time_series.mean():.4f}")
                st.write(f"**Std:** {analyzer.time_series.std():.4f}")
                
                # Data preview
                st.subheader("👀 Data Preview")
                st.dataframe(analyzer.data.head(10))
        
        elif analysis_step == "🔍 ADF Test":
            st.markdown('<h2 class="section-header">🔍 ADF Test Results (Original Series)</h2>', unsafe_allow_html=True)
            
            if st.button("🚀 Run ADF Test"):
                with st.spinner("Running ADF test..."):
                    adf_results = analyzer.run_adf_test(analyzer.time_series)
                    if adf_results:
                        st.session_state.adf_original = adf_results
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Test Statistics")
                            st.metric("ADF Statistic", f"{adf_results['adf_statistic']:.6f}")
                            st.metric("p-value", f"{adf_results['p_value']:.6f}")
                            st.metric("Stationary", "✅ Yes" if adf_results['is_stationary'] else "❌ No")
                            st.metric("Lags Used", adf_results['lags_used'])
                            st.metric("Observations", adf_results['observations'])
                        
                        with col2:
                            st.subheader("📋 Critical Values")
                            for key, value in adf_results['critical_values'].items():
                                st.metric(f"{key}%", f"{value:.6f}")
                        
                        # Interpretation
                        st.subheader("📝 Interpretation")
                        if adf_results['is_stationary']:
                            st.success("✅ The time series is STATIONARY. You can proceed directly to ARIMA modeling.")
                        else:
                            st.warning("⚠️ The time series is NON-STATIONARY. Consider applying differencing before ARIMA modeling.")
                        
                        st.session_state.adf_original = adf_results
                    else:
                        st.error("Failed to run ADF test")
            else:
                st.info("Click the button above to run the ADF test on your time series.")
        
        elif analysis_step == "📉 Differencing":
            st.markdown('<h2 class="section-header">📉 Time Series Differencing</h2>', unsafe_allow_html=True)
            
            if hasattr(st.session_state, 'adf_original') and not st.session_state.adf_original['is_stationary']:
                st.info("🔍 Your series is non-stationary. Differencing can help make it stationary.")
                
                if st.button("🔄 Apply First-Order Differencing"):
                    with st.spinner("Applying differencing..."):
                        success, message = analyzer.apply_differencing()
                        if success:
                            st.success(message)
                            st.session_state.differencing_applied = True
                            
                            # Plot differenced series
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=analyzer.differenced_series.index,
                                y=analyzer.differenced_series.values,
                                mode='lines',
                                name='Differenced Series',
                                line=dict(color='#ff7f0e', width=2)
                            ))
                            fig.update_layout(
                                title="First-Order Differenced Time Series",
                                xaxis_title="Date",
                                yaxis_title="Differenced Value",
                                height=400,
                                hovermode='x unified'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Basic stats
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Mean", f"{analyzer.differenced_series.mean():.6f}")
                            with col2:
                                st.metric("Std", f"{analyzer.differenced_series.std():.6f}")
                            with col3:
                                st.metric("Points", len(analyzer.differenced_series))
                        else:
                            st.error(message)
                else:
                    st.info("Click the button above to apply differencing to your time series.")
            else:
                st.success("✅ Your series is already stationary! No differencing needed.")
        
        elif analysis_step == "🔍 ADF After Differencing":
            st.markdown('<h2 class="section-header">🔍 ADF Test Results (After Differencing)</h2>', unsafe_allow_html=True)
            
            if hasattr(st.session_state, 'differencing_applied') and st.session_state.differencing_applied:
                if st.button("🚀 Run ADF Test (Differenced Series)"):
                    with st.spinner("Running ADF test on differenced series..."):
                        adf_diff_results = analyzer.run_adf_test(analyzer.differenced_series)
                        if adf_diff_results:
                            st.session_state.adf_differenced = adf_diff_results
                            
                            # Display results
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.subheader("📊 Test Statistics")
                                st.metric("ADF Statistic", f"{adf_diff_results['adf_statistic']:.6f}")
                                st.metric("p-value", f"{adf_diff_results['p_value']:.6f}")
                                st.metric("Stationary", "✅ Yes" if adf_diff_results['is_stationary'] else "❌ No")
                                st.metric("Lags Used", adf_diff_results['lags_used'])
                                st.metric("Observations", adf_diff_results['observations'])
                            
                            with col2:
                                st.subheader("📋 Critical Values")
                                for key, value in adf_diff_results['critical_values'].items():
                                    st.metric(f"{key}%", f"{value:.6f}")
                            
                            # Interpretation
                            st.subheader("📝 Interpretation")
                            if adf_diff_results['is_stationary']:
                                st.success("✅ The differenced series is now STATIONARY! You can proceed to ARIMA modeling.")
                            else:
                                st.warning("⚠️ The differenced series is still NON-STATIONARY. Consider second-order differencing.")
                            
                            # Comparison
                            st.subheader("📊 Before vs After Differencing")
                            comparison_df = pd.DataFrame({
                                'Metric': ['ADF Statistic', 'p-value', 'Stationary'],
                                'Original': [
                                    f"{st.session_state.adf_original['adf_statistic']:.6f}",
                                    f"{st.session_state.adf_original['p_value']:.6f}",
                                    "✅ Yes" if st.session_state.adf_original['is_stationary'] else "❌ No"
                                ],
                                'After Differencing': [
                                    f"{adf_diff_results['adf_statistic']:.6f}",
                                    f"{adf_diff_results['p_value']:.6f}",
                                    "✅ Yes" if adf_diff_results['is_stationary'] else "❌ No"
                                ]
                            })
                            st.dataframe(comparison_df, use_container_width=True)
                        else:
                            st.error("Failed to run ADF test on differenced series")
                else:
                    st.info("Click the button above to run ADF test on the differenced series.")
            else:
                st.warning("⚠️ Please apply differencing first in the 'Differencing' step.")
        
        elif analysis_step == "⚙️ ARIMA Model":
            st.markdown('<h2 class="section-header">⚙️ ARIMA Model Analysis</h2>', unsafe_allow_html=True)
            
            if st.button("🚀 Start Hyperparameter Search"):
                with st.spinner("Running hyperparameter search..."):
                    
                    if search_type in ["Grid Search", "Both"]:
                        grid_results = analyzer.grid_search_arima(max_p=3, max_d=2, max_q=3)
                        analyzer.results['grid_search'] = grid_results
                        
                        st.success("✅ Grid Search Completed!")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Grid Search Results")
                            st.write(f"**Best AIC Model:** ARIMA{grid_results['best_params_aic']}")
                            st.write(f"**Best BIC Model:** ARIMA{grid_results['best_params_bic']}")
                            st.write(f"**Best AIC:** {grid_results['best_aic']:.4f}")
                            st.write(f"**Best BIC:** {grid_results['best_bic']:.4f}")
                        
                        with col2:
                            st.subheader("Grid Search - Best Models")
                            if grid_results['best_aic_model']:
                                st.write("**AIC Model Summary:**")
                                st.text(str(grid_results['best_aic_model'].summary()))
                    
                    if search_type in ["Random Search", "Both"]:
                        random_results = analyzer.random_search_arima(n_iterations=30, max_p=3, max_d=2, max_q=3)
                        analyzer.results['random_search'] = random_results
                        
                        st.success("✅ Random Search Completed!")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Random Search Results")
                            st.write(f"**Best AIC Model:** ARIMA{random_results['best_params_aic']}")
                            st.write(f"**Best BIC Model:** ARIMA{random_results['best_params_bic']}")
                            st.write(f"**Best AIC:** {random_results['best_aic']:.4f}")
                            st.write(f"**Best BIC:** {random_results['best_bic']:.4f}")
                        
                        with col2:
                            st.subheader("Random Search - Best Models")
                            if random_results['best_aic_model']:
                                st.write("**AIC Model Summary:**")
                                st.text(str(random_results['best_aic_model'].summary()))
            
            # Model Fitting and Forecasting
            if 'grid_search' in analyzer.results:
                st.markdown('<h3 class="section-header">🔮 Model Fitting & Forecasting</h3>', unsafe_allow_html=True)
                
                if st.button("🎯 Fit Best Model"):
                    # Fit best model
                    best_params = analyzer.fit_best_model(model_criterion.lower())
                    st.success(f"✅ Best {model_criterion} Model Fitted: ARIMA{best_params}")
                    
                    # Calculate metrics
                    metrics = analyzer.calculate_metrics()
                    if metrics:
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("RMSE", f"{metrics['rmse']:.4f}")
                            st.metric("MAE", f"{metrics['mae']:.4f}")
                        
                        with col2:
                            st.metric("MAPE", f"{metrics['mape']:.4f}")
                            st.metric("AIC", f"{metrics['aic']:.4f}")
                        
                        with col3:
                            st.metric("BIC", f"{metrics['bic']:.4f}")
                        
                        # Residuals plot
                        st.subheader("📊 Model Diagnostics")
                        fig = make_subplots(rows=2, cols=2, subplot_titles=('Residuals', 'Fitted vs Actual', 'Residuals Histogram', 'ACF of Residuals'))
                        
                        # Residuals time series
                        fig.add_trace(go.Scatter(x=metrics['residuals'].index, y=metrics['residuals'].values, mode='lines', name='Residuals'), row=1, col=1)
                        
                        # Fitted vs Actual
                        fig.add_trace(go.Scatter(x=analyzer.time_series.dropna().index, y=analyzer.time_series.dropna().values, mode='lines', name='Actual'), row=1, col=2)
                        fig.add_trace(go.Scatter(x=metrics['fitted_values'].index, y=metrics['fitted_values'].values, mode='lines', name='Fitted'), row=1, col=2)
                        
                        # Residuals histogram
                        fig.add_trace(go.Histogram(x=metrics['residuals'].values, nbinsx=30, name='Residuals'), row=2, col=1)
                        
                        # ACF of residuals
                        try:
                            acf_values = plot_acf(metrics['residuals'].dropna(), lags=20, alpha=0.05)
                            fig.add_trace(go.Scatter(x=list(range(len(acf_values[0]))), y=acf_values[0], mode='lines', name='ACF'), row=2, col=2)
                        except:
                            pass
                        
                        fig.update_layout(height=600, title_text="Model Diagnostics")
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Generate forecast
                    if st.button("🔮 Generate Forecast"):
                        forecast = analyzer.generate_forecast(forecast_steps)
                        if forecast:
                            st.success(f"✅ Forecast generated for {forecast_steps} steps!")
                            
                            # Plot forecast
                            fig = go.Figure()
                            
                            # Historical data
                            fig.add_trace(go.Scatter(
                                x=analyzer.time_series.index,
                                y=analyzer.time_series.values,
                                mode='lines',
                                name='Historical Data',
                                line=dict(color='#1f77b4', width=2)
                            ))
                            
                            # Forecast
                            forecast_index = pd.date_range(
                                start=analyzer.time_series.index[-1],
                                periods=forecast_steps + 1,
                                freq='D'
                            )[1:]
                            
                            fig.add_trace(go.Scatter(
                                x=forecast_index,
                                y=forecast['forecast'],
                                mode='lines',
                                name='Forecast',
                                line=dict(color='#ff7f0e', width=2, dash='dash')
                            ))
                            
                            # Confidence intervals
                            fig.add_trace(go.Scatter(
                                x=forecast_index,
                                y=forecast['confidence_intervals'].iloc[:, 1],
                                mode='lines',
                                name='Upper CI',
                                line=dict(color='rgba(255,127,14,0.3)', width=1),
                                showlegend=False
                            ))
                            
                            fig.add_trace(go.Scatter(
                                x=forecast_index,
                                y=forecast['confidence_intervals'].iloc[:, 0],
                                mode='lines',
                                name='Lower CI',
                                line=dict(color='rgba(255,127,14,0.3)', width=1),
                                fill='tonexty',
                                fillcolor='rgba(255,127,14,0.1)',
                                showlegend=False
                            ))
                            
                            fig.update_layout(
                                title="Time Series Forecast",
                                xaxis_title="Date",
                                yaxis_title="Value",
                                height=500,
                                hovermode='x unified'
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Forecast table
                            forecast_df = pd.DataFrame({
                                'Date': forecast_index,
                                'Forecast': forecast['forecast'],
                                'Lower CI': forecast['confidence_intervals'].iloc[:, 0],
                                'Upper CI': forecast['confidence_intervals'].iloc[:, 1]
                            })
                            
                            st.subheader("📊 Forecast Values")
                            st.dataframe(forecast_df)
                            
                            # Download options
                            st.subheader("⬇️ Download Results")
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Download forecast data
                                csv = forecast_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Forecast CSV",
                                    data=csv,
                                    file_name=f"forecast_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                    mime="text/csv"
                                )
                            
                            with col2:
                                # Download model summary
                                if hasattr(analyzer, 'best_arima_model'):
                                    summary_text = f"""
Time Series Analysis Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Data Information:
- Shape: {analyzer.data.shape}
- Date Range: {analyzer.time_series.index.min()} to {analyzer.time_series.index.max()}
- Total Points: {len(analyzer.time_series)}

Best Model: ARIMA{best_params}
- AIC: {metrics['aic']:.4f}
- BIC: {metrics['bic']:.4f}
- RMSE: {metrics['rmse']:.4f}
- MAE: {metrics['mae']:.4f}
- MAPE: {metrics['mape']:.4f}

Forecast Steps: {forecast_steps}
"""
                                    
                                    st.download_button(
                                        label="📥 Download Report",
                                        data=summary_text,
                                        file_name=f"time_series_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                        mime="text/plain"
                                    )
            else:
                st.info("🚀 Start the hyperparameter search to begin ARIMA modeling.")
    
    else:
        # Welcome message
        st.markdown("""
        <div style="text-align: center; padding: 4rem;">
            <h2>🎯 Welcome to Time Series Analysis Sandbox</h2>
            <p style="font-size: 1.3rem; color: #666; margin: 2rem 0;">
                This is your interactive playground for time series analysis! Upload your data and explore the complete workflow.
            </p>
            <div style="margin: 3rem 0;">
                <h3>✨ What You Can Do:</h3>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 2rem; margin: 2rem 0;">
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 2rem; border-radius: 15px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);">
                        <h4>📊 Raw Visualization</h4>
                        <p>Upload your data and see beautiful interactive time series plots</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%); color: white; padding: 2rem; border-radius: 15px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);">
                        <h4>🔍 Stationarity Testing</h4>
                        <p>Run ADF tests to check if your series is stationary</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; padding: 2rem; border-radius: 15px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);">
                        <h4>📉 Differencing</h4>
                        <p>Apply differencing to make non-stationary series stationary</p>
                    </div>
                    <div style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); color: #333; padding: 2rem; border-radius: 15px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);">
                        <h4>⚙️ ARIMA Modeling</h4>
                        <p>Grid search and random search for optimal parameters</p>
                    </div>
                </div>
            </div>
            <div style="margin: 2rem 0;">
                <h3>🚀 Getting Started:</h3>
                <ol style="text-align: left; display: inline-block; font-size: 1.1rem;">
                    <li>📁 Upload your CSV or Excel file in the sidebar</li>
                    <li>📋 Let the app auto-detect your date and value columns</li>
                    <li>📊 Start with the Raw Graph to visualize your data</li>
                    <li>🔍 Run ADF tests to check stationarity</li>
                    <li>📉 Apply differencing if needed</li>
                    <li>⚙️ Build ARIMA models with hyperparameter search</li>
                    <li>🔮 Generate forecasts with confidence intervals</li>
                    <li>⬇️ Download your results for further analysis</li>
                </ol>
            </div>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
