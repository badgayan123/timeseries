import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Time Series Analysis Sandbox", layout="wide")

st.title("📊 Time Series Analysis Sandbox")

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'ts' not in st.session_state:
    st.session_state.ts = None
if 'missing_values_handled' not in st.session_state:
    st.session_state.missing_values_handled = False
if 'diff_order' not in st.session_state:
    st.session_state.diff_order = 0
if 'diff_history' not in st.session_state:
    st.session_state.diff_history = []

# Left Sidebar for navigation only
with st.sidebar:
    st.header("🧭 Navigation")
    
    # File upload
    uploaded_file = st.file_uploader("📁 Upload CSV/Excel", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                data = pd.read_csv(uploaded_file)
            else:
                data = pd.read_excel(uploaded_file)
            
            st.success("✅ Data loaded!")
            
            # Auto-detect columns
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                value_col = numeric_cols[-1]
                
                # Try to detect date column
                date_col = None
                for col in data.columns:
                    try:
                        pd.to_datetime(data[col])
                        date_col = col
                        break
                    except:
                        continue
                
                if date_col:
                    # Convert date column and handle datetime properly
                    data[date_col] = pd.to_datetime(data[date_col])
                    data = data.sort_values(date_col).reset_index(drop=True)
                    
                    # Create time series
                    ts = pd.Series(data[value_col].values, index=data[date_col]).dropna()
                    
                    # Store in session state
                    st.session_state.data = data
                    st.session_state.ts = ts
                    
                    # Check for missing values
                    missing_count = ts.isnull().sum()
                    if missing_count > 0:
                        st.warning(f"⚠️ Missing Values: {missing_count}")
                        st.session_state.missing_values_handled = False
                    else:
                        st.success("✅ No Missing Values")
                        st.session_state.missing_values_handled = True
                    
                    # Progress indicator
                    st.subheader("📊 Analysis Progress")
                    progress_steps = ["Data Loaded", "Missing Values", "Visualization", "Stationarity", "ARIMA"]
                    current_step = 0 if not st.session_state.missing_values_handled else 1
                    st.progress((current_step + 1) / len(progress_steps))
                    st.caption(f"Step {current_step + 1} of {len(progress_steps)}")
                    
                else:
                    st.error("❌ Could not detect date column")
            else:
                st.error("❌ No numeric columns found")
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
    else:
        st.info("📁 Please upload a file to begin analysis")

# Main content area
if st.session_state.data is not None and st.session_state.ts is not None:
    data = st.session_state.data
    ts = st.session_state.ts
    
    # Get column names
    date_col = None
    value_col = None
    for col in data.columns:
        try:
            pd.to_datetime(data[col])
            date_col = col
            break
        except:
            continue
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        value_col = numeric_cols[-1]
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Overview", 
        "🔍 Missing Values", 
        "📈 Raw Visualization", 
        "⚡ Stationarity & Differencing", 
        "⚙️ ARIMA & Forecasting"
    ])
    
    with tab1:
        st.markdown("## 📊 Data Overview & Quality Check")
        
        # Data info
        st.subheader("📋 Data Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Date Column", date_col if date_col else "Not detected")
        with col2:
            st.metric("Value Column", value_col if value_col else "Not detected")
        with col3:
            st.metric("Total Points", len(ts))
        with col4:
            st.metric("Date Range", f"{(ts.index.max() - ts.index.min()).days} days")
        
        st.write(f"**Full Range:** {ts.index.min().strftime('%Y-%m-%d')} to {ts.index.max().strftime('%Y-%m-%d')}")
        
        # Data quality metrics
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("📋 Data Quality Metrics")
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Total Rows", len(data))
            with metric_cols[1]:
                st.metric("Total Columns", len(data.columns))
            with metric_cols[2]:
                st.metric("Missing Values", ts.isnull().sum())
            with metric_cols[3]:
                st.metric("Memory Usage", f"{data.memory_usage(deep=True).sum() / 1024:.1f} KB")
            
            # Data types
            st.subheader("🔍 Data Structure")
            st.write("**Data Types:**")
            st.write(data.dtypes)
            
            # Data preview - convert datetime to string to avoid serialization issues
            st.subheader("👀 Data Preview")
            preview_data = data.copy()
            if date_col:
                preview_data[date_col] = preview_data[date_col].dt.strftime('%Y-%m-%d')
            st.dataframe(preview_data.head(10))
            
        with col2:
            st.subheader("📊 Quick Statistics")
            st.write(f"**Shape:** {data.shape}")
            st.write(f"**Date Range:** {ts.index.min().strftime('%Y-%m-%d')} to {ts.index.max().strftime('%Y-%m-%d')}")
            st.write(f"**Total Points:** {len(ts)}")
            st.write(f"**Mean:** {ts.mean():.4f}")
            st.write(f"**Std:** {ts.std():.4f}")
            st.write(f"**Min:** {ts.min():.4f}")
            st.write(f"**Max:** {ts.max():.4f}")
    
    with tab2:
        st.markdown("## 🔍 Missing Values Analysis & Imputation")
        
        if not st.session_state.missing_values_handled:
            # Analyze missing values
            missing_ts = ts.isnull()
            missing_count = missing_ts.sum()
            missing_percentage = (missing_count / len(ts)) * 100
            
            if missing_count > 0:
                st.warning(f"⚠️ **Missing Values Detected:** {missing_count} ({missing_percentage:.2f}%)")
                
                # Missing values metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Missing Values", missing_count)
                with col2:
                    st.metric("Missing %", f"{missing_percentage:.2f}%")
                with col3:
                    st.metric("Valid Values", len(ts) - missing_count)
                with col4:
                    st.metric("Total Values", len(ts))
                
                # Missing values visualization
                st.subheader("📈 Missing Values Pattern")
                fig_missing = go.Figure()
                fig_missing.add_trace(go.Scatter(
                    x=ts.index,
                    y=ts.values,
                    mode='lines',
                    name='Time Series',
                    line=dict(color='#1f77b4', width=1)
                ))
                
                # Highlight missing values
                missing_indices = ts.index[ts.isnull()]
                if len(missing_indices) > 0:
                    fig_missing.add_trace(go.Scatter(
                        x=missing_indices,
                        y=[ts.mean()] * len(missing_indices),
                        mode='markers',
                        name='Missing Values',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
                
                fig_missing.update_layout(
                    title="Time Series with Missing Values Highlighted",
                    xaxis_title="Date",
                    yaxis_title="Value",
                    height=400
                )
                st.plotly_chart(fig_missing, use_container_width=True)
                
                # Download options
                st.subheader("📥 Download Options")
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    # Download as HTML
                    html_bytes = fig_missing.to_html(include_plotlyjs="cdn")
                    st.download_button(
                        label="🌐 Download as HTML",
                        data=html_bytes,
                        file_name="missing_values_visualization.html",
                        mime="text/html"
                    )
                
                with col_d2:
                    # Download data as CSV - convert datetime to string
                    missing_data = pd.DataFrame({
                        'Date': ts.index.strftime('%Y-%m-%d'),
                        'Value': ts.values,
                        'Is_Missing': ts.isnull()
                    })
                    csv_data = missing_data.to_csv(index=False)
                    st.download_button(
                        label="📊 Download Data as CSV",
                        data=csv_data,
                        file_name="missing_values_data.csv",
                        mime="text/csv"
                    )
                
                # Imputation options
                st.subheader("🔄 How to Handle Missing Values?")
                st.write("Choose an imputation method based on your data characteristics:")
                
                imputation_method = st.selectbox(
                    "Select Imputation Method:",
                    [
                        "Forward Fill (ffill) - Use previous value",
                        "Backward Fill (bfill) - Use next value", 
                        "Linear Interpolation - Connect points linearly",
                        "Mean Imputation - Use average value",
                        "Median Imputation - Use middle value"
                    ],
                    help="Forward fill is good for time series, linear interpolation for smooth data"
                )
                
                if st.button("🚀 Apply Imputation"):
                    with st.spinner("Applying imputation..."):
                        ts_imputed = ts.copy()
                        
                        if "Forward Fill" in imputation_method:
                            ts_imputed = ts_imputed.fillna(method='ffill')
                        elif "Backward Fill" in imputation_method:
                            ts_imputed = ts_imputed.fillna(method='bfill')
                        elif "Linear Interpolation" in imputation_method:
                            ts_imputed = ts_imputed.interpolate(method='linear')
                        elif "Mean Imputation" in imputation_method:
                            ts_imputed = ts_imputed.fillna(ts_imputed.mean())
                        elif "Median Imputation" in imputation_method:
                            ts_imputed = ts_imputed.fillna(ts_imputed.median())
                        
                        # Update session state
                        st.session_state.ts = ts_imputed
                        st.session_state.missing_values_handled = True
                        
                        st.success(f"✅ Imputation completed using {imputation_method.split(' - ')[0]}!")
                        
                        # Show before/after comparison
                        st.subheader("📊 Before vs After Imputation")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Before Imputation:**")
                            st.write(f"- Missing values: {missing_count}")
                            st.write(f"- Missing %: {missing_percentage:.2f}%")
                        
                        with col2:
                            st.write("**After Imputation:**")
                            st.write(f"- Missing values: {ts_imputed.isnull().sum()}")
                            st.write(f"- Missing %: {(ts_imputed.isnull().sum() / len(ts_imputed)) * 100:.2f}%")
                        
                        # Plot comparison
                        fig_comp = go.Figure()
                        fig_comp.add_trace(go.Scatter(
                            x=ts.index,
                            y=ts.values,
                            mode='lines',
                            name='Original (with missing)',
                            line=dict(color='#1f77b4', width=1)
                        ))
                        fig_comp.add_trace(go.Scatter(
                            x=ts_imputed.index,
                            y=ts_imputed.values,
                            mode='lines',
                            name='After Imputation',
                            line=dict(color='#2ca02c', width=2)
                        ))
                        fig_comp.update_layout(
                            title="Comparison: Before vs After Imputation",
                            xaxis_title="Date",
                            yaxis_title="Value",
                            height=400
                        )
                        st.plotly_chart(fig_comp, use_container_width=True)
                        
                        # Download comparison
                        st.subheader("📥 Download Comparison")
                        col_d1, col_d2 = st.columns(2)
                        
                        with col_d1:
                            html_bytes = fig_comp.to_html(include_plotlyjs="cdn")
                            st.download_button(
                                label="🌐 Download as HTML",
                                data=html_bytes,
                                file_name="imputation_comparison.html",
                                mime="text/html"
                            )
                        
                        with col_d2:
                            comparison_data = pd.DataFrame({
                                'Date': ts.index.strftime('%Y-%m-%d'),
                                'Original_Value': ts.values,
                                'Imputed_Value': ts_imputed.values,
                                'Difference': ts_imputed.values - ts.values
                            })
                            csv_data = comparison_data.to_csv(index=False)
                            st.download_button(
                                label="📊 Download Data as CSV",
                                data=csv_data,
                                file_name="imputation_comparison_data.csv",
                                mime="text/csv"
                            )
            else:
                st.success("✅ **No Missing Values Found!** Your data is clean and ready for analysis.")
                st.session_state.missing_values_handled = True
        else:
            st.success("✅ **Missing Values Already Handled!** You can proceed to other analysis steps.")
    
    with tab3:
        st.markdown("## 📈 Raw Time Series Visualization")
        
        if st.session_state.missing_values_handled:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ts.index, y=ts.values, mode='lines', name='Time Series'))
                fig.update_layout(
                    title="Raw Time Series", 
                    xaxis_title="Date", 
                    yaxis_title="Value", 
                    height=500,
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Download options
                st.subheader("📥 Download Options")
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    html_bytes = fig.to_html(include_plotlyjs="cdn")
                    st.download_button(
                        label="🌐 Download as HTML",
                        data=html_bytes,
                        file_name="raw_time_series.html",
                        mime="text/html"
                    )
                
                with col_d2:
                    ts_data = pd.DataFrame({
                        'Date': ts.index.strftime('%Y-%m-%d'),
                        'Value': ts.values
                    })
                    csv_data = ts_data.to_csv(index=False)
                    st.download_button(
                        label="📊 Download Data as CSV",
                        data=csv_data,
                        file_name="raw_time_series_data.csv",
                        mime="text/csv"
                    )
            
            with col2:
                st.subheader("📋 Data Information")
                st.write(f"**Shape:** {data.shape}")
                st.write(f"**Date Range:** {ts.index.min().strftime('%Y-%m-%d')} to {ts.index.max().strftime('%Y-%m-%d')}")
                st.write(f"**Total Points:** {len(ts)}")
                st.write(f"**Mean:** {ts.mean():.4f}")
                st.write(f"**Std:** {ts.std():.4f}")
                
                # Additional statistics
                st.subheader("📊 Statistical Summary")
                st.write(f"**Skewness:** {ts.skew():.4f}")
                st.write(f"**Kurtosis:** {ts.kurtosis():.4f}")
                st.write(f"**Variance:** {ts.var():.4f}")
        else:
            st.warning("⚠️ Please handle missing values first in the 'Missing Values' tab.")
    
    with tab4:
        st.markdown("## ⚡ Stationarity Testing & Differencing")
        
        if st.session_state.missing_values_handled:
            # Create sub-tabs for stationarity and differencing
            subtab1, subtab2, subtab3 = st.tabs(["🔍 ADF Test", "📉 Differencing", "🔍 ADF After Differencing"])
            
            with subtab1:
                st.markdown("### 🔍 ADF Test Results (Original Series)")
                
                if st.button("🚀 Run ADF Test"):
                    with st.spinner("Running ADF test..."):
                        adf_result = adfuller(ts.dropna())
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Test Statistics")
                            st.metric("ADF Statistic", f"{adf_result[0]:.6f}")
                            st.metric("p-value", f"{adf_result[1]:.6f}")
                            st.metric("Stationary", "✅ Yes" if adf_result[1] <= 0.05 else "❌ No")
                            st.metric("Lags Used", adf_result[2])
                            st.metric("Observations", adf_result[3])
                        
                        with col2:
                            st.subheader("📋 Critical Values")
                            for key, value in adf_result[4].items():
                                st.metric(f"{key}%", f"{value:.6f}")
                        
                        # Interpretation
                        st.subheader("📝 Interpretation")
                        if adf_result[1] <= 0.05:
                            st.success("✅ The time series is STATIONARY. You can proceed directly to ARIMA modeling.")
                        else:
                            st.warning("⚠️ The time series is NON-STATIONARY. Consider applying differencing before ARIMA modeling.")
                        
                        # Store result in session state
                        st.session_state.adf_original = {
                            'adf_statistic': adf_result[0],
                            'p_value': adf_result[1],
                            'is_stationary': adf_result[1] <= 0.05
                        }
                else:
                    st.info("Click the button above to run the ADF test on your time series.")
            
            with subtab2:
                st.markdown("### 📉 Time Series Differencing")
                
                if 'adf_original' in st.session_state and not st.session_state.adf_original['is_stationary']:
                    st.info("🔍 Your series is non-stationary. Differencing can help make it stationary.")
                    
                    # Differencing options
                    st.subheader("🔄 Differencing Options")
                    diff_order = st.selectbox(
                        "Select Differencing Order:",
                        ["First Order (d=1)", "Second Order (d=2)", "Third Order (d=3)"],
                        help="Higher orders may be needed for very non-stationary series"
                    )
                    
                    # Map selection to actual differencing order
                    diff_map = {
                        "First Order (d=1)": 1,
                        "Second Order (d=2)": 2,
                        "Third Order (d=3)": 3
                    }
                    current_diff_order = diff_map[diff_order]
                    
                    if st.button(f"🔄 Apply {diff_order} Differencing"):
                        with st.spinner(f"Applying {diff_order.lower()} differencing..."):
                            # Apply differencing based on order
                            if current_diff_order == 1:
                                diff_ts = ts.diff().dropna()
                            elif current_diff_order == 2:
                                diff_ts = ts.diff().diff().dropna()
                            elif current_diff_order == 3:
                                diff_ts = ts.diff().diff().diff().dropna()
                            
                            # Store differenced series with order info
                            st.session_state.differenced_series = diff_ts
                            st.session_state.diff_order = current_diff_order
                            
                            # Plot differenced series
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=diff_ts.index, 
                                y=diff_ts.values, 
                                mode='lines', 
                                name=f'{diff_order} Differenced Series'
                            ))
                            fig.update_layout(
                                title=f"{diff_order} Differenced Time Series", 
                                xaxis_title="Date", 
                                yaxis_title="Differenced Value", 
                                height=400
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Download options for differenced series graph
                            st.subheader("📥 Download Differenced Series Graph")
                            col_d1, col_d2 = st.columns(2)
                            
                            with col_d1:
                                # Download as HTML (interactive)
                                html_bytes = fig.to_html(include_plotlyjs="cdn")
                                st.download_button(
                                    label="🌐 Download as HTML",
                                    data=html_bytes,
                                    file_name=f"differenced_series_d{current_diff_order}.html",
                                    mime="text/html"
                                )
                            
                            with col_d2:
                                # Download differenced data as CSV
                                diff_data = pd.DataFrame({
                                    'Date': diff_ts.index.strftime('%Y-%m-%d'),
                                    'Differenced_Value': diff_ts.values
                                })
                                csv_data = diff_data.to_csv(index=False)
                                st.download_button(
                                    label="📊 Download Data as CSV",
                                    data=csv_data,
                                    file_name=f"differenced_series_d{current_diff_order}_data.csv",
                                    mime="text/csv"
                                )
                            
                            # Basic stats
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Mean", f"{diff_ts.mean():.6f}")
                            with col2:
                                st.metric("Std", f"{diff_ts.std():.6f}")
                            with col3:
                                st.metric("Points", len(diff_ts))
                            
                            st.success(f"✅ {diff_order} differencing applied successfully!")
                            
                            # Show differencing history
                            if 'diff_history' not in st.session_state:
                                st.session_state.diff_history = []
                            
                            st.session_state.diff_history.append({
                                'order': current_diff_order,
                                'series': diff_ts,
                                'mean': diff_ts.mean(),
                                'std': diff_ts.std()
                            })
                            
                            # Display differencing history
                            if len(st.session_state.diff_history) > 1:
                                st.subheader("📊 Differencing History")
                                history_df = pd.DataFrame([
                                    {
                                        'Order': f"d={h['order']}", 
                                        'Mean': f"{h['mean']:.6f}", 
                                        'Std': f"{h['std']:.6f}", 
                                        'Points': len(h['series'])
                                    } for h in st.session_state.diff_history
                                ])
                                st.dataframe(history_df, use_container_width=True)
                                
                                # Plot all differenced series for comparison
                                st.subheader("📈 Comparison of All Differenced Series")
                                fig_comp = go.Figure()
                                
                                # Original series
                                fig_comp.add_trace(go.Scatter(
                                    x=ts.index, y=ts.values, 
                                    mode='lines', name='Original Series',
                                    line=dict(color='#1f77b4', width=2)
                                ))
                                
                                # All differenced series
                                colors = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
                                for i, hist in enumerate(st.session_state.diff_history):
                                    fig_comp.add_trace(go.Scatter(
                                        x=hist['series'].index, y=hist['series'].values,
                                        mode='lines', name=f"d={hist['order']}",
                                        line=dict(color=colors[i % len(colors)], width=2)
                                    ))
                                
                                fig_comp.update_layout(
                                    title="Comparison: Original vs All Differenced Series",
                                    xaxis_title="Date", yaxis_title="Value", height=500
                                )
                                st.plotly_chart(fig_comp, use_container_width=True)
                                
                                # Download options for comparison graph
                                st.subheader("📥 Download Comparison Graph")
                                col_d1, col_d2 = st.columns(2)
                                
                                with col_d1:
                                    # Download as HTML (interactive)
                                    html_bytes = fig_comp.to_html(include_plotlyjs="cdn")
                                    st.download_button(
                                        label="🌐 Download as HTML",
                                        data=html_bytes,
                                        file_name="differencing_comparison.html",
                                        mime="text/html"
                                    )
                                
                                with col_d2:
                                    # Download comparison data as CSV
                                    comp_data = pd.DataFrame({
                                        'Date': ts.index.strftime('%Y-%m-%d'),
                                        'Original_Value': ts.values
                                    })
                                    # Add differenced series data
                                    for i, hist in enumerate(st.session_state.diff_history):
                                        comp_data[f'Differenced_d{hist["order"]}'] = hist['series'].reindex(ts.index)
                                    
                                    csv_data = comp_data.to_csv(index=False)
                                    st.download_button(
                                        label="📊 Download Data as CSV",
                                        data=csv_data,
                                        file_name="differencing_comparison_data.csv",
                                        mime="text/csv"
                                    )
                else:
                    if 'adf_original' not in st.session_state:
                        st.warning("⚠️ Please run ADF test first to check stationarity.")
                    else:
                        st.success("✅ Your series is already stationary! No differencing needed.")
            
            with subtab3:
                st.markdown("### 🔍 ADF Test Results (After Differencing)")
                
                if 'differenced_series' in st.session_state:
                    # Show current differencing info
                    current_diff_order = st.session_state.diff_order
                    st.info(f"🔍 Testing series after {current_diff_order}-order differencing")
                    
                    if st.button("🚀 Run ADF Test (Differenced Series)"):
                        with st.spinner("Running ADF test on differenced series..."):
                            diff_ts = st.session_state.differenced_series
                            adf_diff_result = adfuller(diff_ts.dropna())
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.subheader("📊 Test Statistics")
                                st.metric("ADF Statistic", f"{adf_diff_result[0]:.6f}")
                                st.metric("p-value", f"{adf_diff_result[1]:.6f}")
                                st.metric("Stationary", "✅ Yes" if adf_diff_result[1] <= 0.05 else "❌ No")
                                st.metric("Lags Used", adf_diff_result[2])
                                st.metric("Observations", adf_diff_result[3])
                            
                            with col2:
                                st.subheader("📋 Critical Values")
                                for key, value in adf_diff_result[4].items():
                                    st.metric(f"{key}%", f"{value:.6f}")
                            
                            # Interpretation with guidance
                            st.subheader("📝 Interpretation")
                            if adf_diff_result[1] <= 0.05:
                                st.success(f"✅ The {current_diff_order}-order differenced series is now STATIONARY! You can proceed to ARIMA modeling.")
                                st.info(f"💡 **Recommendation**: Use d={current_diff_order} in your ARIMA model")
                                
                                # Show final differencing summary
                                if 'diff_history' in st.session_state:
                                    st.subheader("🎯 Final Differencing Summary")
                                    final_summary = pd.DataFrame([
                                        {
                                            'Series': 'Original',
                                            'Order': 'd=0',
                                            'Mean': f"{ts.mean():.6f}",
                                            'Std': f"{ts.std():.6f}",
                                            'Stationary': "❌ No"
                                        }
                                    ] + [
                                        {
                                            'Series': f'Differenced (d={h["order"]})',
                                            'Order': f'd={h["order"]}',
                                            'Mean': f"{h['mean']:.6f}",
                                            'Std': f"{h['std']:.6f}",
                                            'Stationary': "✅ Yes" if h['order'] == current_diff_order else "❌ No"
                                        } for h in st.session_state.diff_history
                                    ])
                                    st.dataframe(final_summary, use_container_width=True)
                            else:
                                st.warning(f"⚠️ The {current_diff_order}-order differenced series is still NON-STATIONARY.")
                                
                                if current_diff_order < 3:
                                    st.info(f"💡 **Next Step**: Try {(current_diff_order + 1)}-order differencing in the 'Differencing' step")
                                else:
                                    st.warning("⚠️ **Warning**: 3rd-order differencing applied. Consider if your series needs transformation or if it's appropriate for ARIMA modeling.")
                                
                                # Show current differencing summary
                                if 'diff_history' in st.session_state:
                                    st.subheader("📊 Current Differencing Summary")
                                    current_summary = pd.DataFrame([
                                        {
                                            'Series': 'Original',
                                            'Order': 'd=0',
                                            'Mean': f"{ts.mean():.6f}",
                                            'Std': f"{ts.std():.6f}",
                                            'Stationary': "❌ No"
                                        }
                                    ] + [
                                        {
                                            'Series': f'Differenced (d={h["order"]})',
                                            'Order': f'd={h["order"]}',
                                            'Mean': f"{h['mean']:.6f}",
                                            'Std': f"{h['std']:.6f}",
                                            'Stationary': "❌ No"
                                        } for h in st.session_state.diff_history
                                    ])
                                    st.dataframe(current_summary, use_container_width=True)
                            
                            # Comparison with original
                            st.subheader("📊 Before vs After Differencing")
                            comparison_df = pd.DataFrame({
                                'Metric': ['ADF Statistic', 'p-value', 'Stationary', 'Differencing Order'],
                                'Original': [
                                    f"{st.session_state.adf_original['adf_statistic']:.6f}",
                                    f"{st.session_state.adf_original['p_value']:.6f}",
                                    "✅ Yes" if st.session_state.adf_original['is_stationary'] else "❌ No",
                                    "d=0"
                                ],
                                f'After d={current_diff_order} Differencing': [
                                    f"{adf_diff_result[0]:.6f}",
                                    f"{adf_diff_result[1]:.6f}",
                                    "✅ Yes" if adf_diff_result[1] <= 0.05 else "❌ No",
                                    f"d={current_diff_order}"
                                ]
                            })
                            st.dataframe(comparison_df, use_container_width=True)
                            
                            # Store the ADF result for this differencing order
                            st.session_state.adf_differenced = {
                                'adf_statistic': adf_diff_result[0],
                                'p_value': adf_diff_result[1],
                                'is_stationary': adf_diff_result[1] <= 0.05,
                                'diff_order': current_diff_order
                            }
                else:
                    st.warning("⚠️ Please apply differencing first in the 'Differencing' step.")
        else:
            st.warning("⚠️ Please handle missing values first in the 'Missing Values' tab.")
    
    with tab5:
        st.markdown("## ⚙️ ARIMA Modeling & Forecasting")
        
        if st.session_state.missing_values_handled:
            # ARIMA parameters
            st.subheader("⚙️ ARIMA Parameters")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                max_p = st.slider("Max p", 0, 5, 3)
            with col2:
                max_d = st.slider("Max d", 0, 3, 2)
            with col3:
                max_q = st.slider("Max q", 0, 5, 3)
            with col4:
                forecast_steps = st.slider("Forecast Steps", 1, 50, 12)
            
            if st.button("🚀 Start Grid Search"):
                with st.spinner("Running grid search..."):
                    best_aic = float('inf')
                    best_bic = float('inf')
                    best_params_aic = None
                    best_params_bic = None
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    total_combinations = (max_p + 1) * (max_d + 1) * (max_q + 1)
                    combinations_tested = 0
                    
                    for p in range(max_p + 1):
                        for d in range(max_d + 1):
                            for q in range(max_q + 1):
                                try:
                                    model = ARIMA(ts, order=(p, d, q))
                                    fitted = model.fit()
                                    
                                    if fitted.aic < best_aic:
                                        best_aic = fitted.aic
                                        best_params_aic = (p, d, q)
                                    
                                    if fitted.bic < best_bic:
                                        best_bic = fitted.bic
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
                    
                    st.success("✅ Grid Search Completed!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Grid Search Results")
                        st.write(f"**Best AIC Model:** ARIMA{best_params_aic}")
                        st.write(f"**Best BIC Model:** ARIMA{best_params_bic}")
                        st.write(f"**Best AIC:** {best_aic:.4f}")
                        st.write(f"**Best BIC:** {best_bic:.4f}")
                    
                    # Store results in session state
                    st.session_state.grid_results = {
                        'best_params_aic': best_params_aic,
                        'best_params_bic': best_params_bic,
                        'best_aic': best_aic,
                        'best_bic': best_bic
                    }
            
            # Model fitting and forecasting
            if 'grid_results' in st.session_state:
                st.markdown("### 🔮 Model Fitting & Forecasting")
                
                if st.button("🎯 Fit Best AIC Model"):
                    with st.spinner("Fitting best model..."):
                        best_params = st.session_state.grid_results['best_params_aic']
                        best_model = ARIMA(ts, order=best_params).fit()
                        
                        # Generate forecast
                        forecast = best_model.forecast(steps=forecast_steps)
                        conf_int = best_model.get_forecast(steps=forecast_steps).conf_int()
                        
                        # Plot forecast
                        fig = go.Figure()
                        
                        # Historical data
                        fig.add_trace(go.Scatter(
                            x=ts.index,
                            y=ts.values,
                            mode='lines',
                            name='Historical Data',
                            line=dict(color='#1f77b4', width=2)
                        ))
                        
                        # Forecast
                        forecast_index = pd.date_range(
                            start=ts.index[-1],
                            periods=forecast_steps + 1,
                            freq='D'
                        )[1:]
                        
                        fig.add_trace(go.Scatter(
                            x=forecast_index,
                            y=forecast,
                            mode='lines',
                            name='Forecast',
                            line=dict(color='#ff7f0e', width=2, dash='dash')
                        ))
                        
                        # Confidence intervals
                        fig.add_trace(go.Scatter(
                            x=forecast_index,
                            y=conf_int.iloc[:, 1],
                            mode='lines',
                            name='Upper CI',
                            line=dict(color='rgba(255,127,14,0.3)', width=1),
                            showlegend=False
                        ))
                        
                        fig.add_trace(go.Scatter(
                            x=forecast_index,
                            y=conf_int.iloc[:, 0],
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
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Download options
                        st.subheader("📥 Download Options")
                        col_d1, col_d2 = st.columns(2)
                        
                        with col_d1:
                            html_bytes = fig.to_html(include_plotlyjs="cdn")
                            st.download_button(
                                label="🌐 Download as HTML",
                                data=html_bytes,
                                file_name="time_series_forecast.html",
                                mime="text/html"
                            )
                        
                        with col_d2:
                            forecast_data = pd.DataFrame({
                                'Date': forecast_index.strftime('%Y-%m-%d'),
                                'Forecast': forecast,
                                'Lower_CI': conf_int.iloc[:, 0],
                                'Upper_CI': conf_int.iloc[:, 1]
                            })
                            csv_data = forecast_data.to_csv(index=False)
                            st.download_button(
                                label="📊 Download Data as CSV",
                                data=csv_data,
                                file_name="forecast_data.csv",
                                mime="text/csv"
                            )
                        
                        # Forecast table
                        forecast_df = pd.DataFrame({
                            'Date': forecast_index.strftime('%Y-%m-%d'),
                            'Forecast': forecast,
                            'Lower CI': conf_int.iloc[:, 0],
                            'Upper CI': conf_int.iloc[:, 1]
                        })
                        
                        st.subheader("📊 Forecast Values")
                        st.dataframe(forecast_df)
            else:
                st.info("🚀 Start the grid search to begin ARIMA modeling.")
        else:
            st.warning("⚠️ Please handle missing values first in the 'Missing Values' tab.")

else:
    # Welcome message when no file uploaded
    st.markdown("""
    <div style="text-align: center; padding: 4rem;">
        <h2>🎯 Welcome to Time Series Analysis Sandbox</h2>
        <p style="font-size: 1.3rem; color: #666; margin: 2rem 0;">
            This is your interactive playground for time series analysis! Upload your data and explore the complete workflow.
        </p>
        <div style="margin: 3rem 0;">
            <h3>✨ What You Can Do:</h3>
            <ul style="text-align: left; display: inline-block; font-size: 1.1rem;">
                <li>📊 Upload and visualize your time series data</li>
                <li>🔍 Detect and handle missing values with smart imputation</li>
                <li>📈 Create beautiful visualizations</li>
                <li>⬇️ Download your results for further analysis</li>
            </ul>
        </div>
        <div style="margin: 2rem 0;">
            <h3>🚀 Getting Started:</h3>
            <ol style="text-align: left; display: inline-block; font-size: 1.1rem;">
                <li>📁 Upload your CSV or Excel file in the left sidebar</li>
                <li>📋 Let the app auto-detect your date and value columns</li>
                <li>🔍 Check for missing values and apply imputation if needed</li>
                <li>📊 Start with the Data Overview to understand your data</li>
                <li>📈 Visualize your time series</li>
                <li>⬇️ Download your results for further analysis</li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)
