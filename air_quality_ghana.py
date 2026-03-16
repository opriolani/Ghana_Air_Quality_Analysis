"""
Air Quality Analysis - Ghana
Optimized time series forecasting for PM2.5 levels in Ghana cities using ARIMA and AutoReg
"""

import warnings
import pickle
import json
from pathlib import Path
from typing import Tuple, Dict, Any, List
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.filterwarnings("ignore")

# Configuration
OUTPUT_DIR = Path("./results")
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

# Style configuration
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 6)
plt.rcParams["font.size"] = 10


def generate_ghana_air_quality_data(
    days: int = 365,
    cities: List[str] = None,
    random_seed: int = RANDOM_STATE
) -> pd.DataFrame:
    """
    Generate realistic Ghana air quality (PM2.5) time series data.
    
    Args:
        days: Number of days of data to generate
        cities: List of Ghana cities
        random_seed: Random seed for reproducibility
    
    Returns:
        DataFrame with datetime index and PM2.5 readings
    """
    if cities is None:
        cities = ["Accra", "Kumasi", "Takoradi", "Sekondi", "Cape Coast"]
    
    np.random.seed(random_seed)
    
    # Create date range
    start_date = datetime(2023, 1, 1)
    dates = pd.date_range(start=start_date, periods=days*24, freq='h')  # hourly for specified days
    
    # City characteristics (base PM2.5 levels)
    city_profiles = {
        "Accra": {"base": 35, "variation": 15, "seasonal": 8},      # Coastal, moderate
        "Kumasi": {"base": 42, "variation": 18, "seasonal": 12},    # Industrial, higher
        "Takoradi": {"base": 30, "variation": 12, "seasonal": 6},   # Port city, lower
        "Sekondi": {"base": 32, "variation": 13, "seasonal": 7},
        "Cape Coast": {"base": 28, "variation": 10, "seasonal": 5}  # Coastal, lower
    }
    
    data = []
    
    for city in cities:
        profile = city_profiles[city]
        readings = []
        
        for i, date in enumerate(dates):
            # Base level
            base = profile["base"]
            
            # Seasonal component (higher in dry season)
            month = date.month
            seasonal = profile["seasonal"] * np.sin(2 * np.pi * (month - 1) / 12)
            
            # Daily cycle (higher during day)
            hour = date.hour
            daily_cycle = 5 * np.sin(2 * np.pi * (hour - 6) / 24)
            
            # Random noise
            noise = np.random.normal(0, profile["variation"])
            
            # Autocorrelation (persistence in air quality)
            if i > 0:
                autocorr = 0.7 * readings[-1]
            else:
                autocorr = 0
            
            # Combine components
            pm25 = base + seasonal + daily_cycle + noise + 0.2 * autocorr
            pm25 = max(5, pm25)  # Minimum realistic value
            
            readings.append(pm25)
        
        # Create dataframe for this city
        city_data = pd.DataFrame({
            "datetime": dates,
            "PM25": readings,
            "city": city
        })
        data.append(city_data)
    
    return pd.concat(data, ignore_index=True)


def prepare_time_series(
    df: pd.DataFrame,
    city: str,
    window: int = 7
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Prepare time series data for a specific city.
    
    Args:
        df: Raw data
        city: City name
        window: Rolling average window in days (for smoothing)
    
    Returns:
        Tuple of (time series, summary dataframe)
    """
    city_data = df[df["city"] == city].copy()
    city_data = city_data.sort_values("datetime")
    
    # Create time series with hourly frequency
    y = city_data.set_index("datetime")["PM25"]
    y.index = pd.to_datetime(y.index)
    
    # Remove any duplicates in index
    y = y[~y.index.duplicated(keep='first')]
    
    # Calculate statistics
    summary = pd.DataFrame({
        "Metric": ["Mean PM2.5", "Std Dev", "Min", "Max", "Median"],
        "Value": [
            y.mean(),
            y.std(),
            y.min(),
            y.max(),
            y.median()
        ]
    })
    
    return y, summary


def split_train_test(
    y: pd.Series,
    test_size: float = 0.2
) -> Tuple[pd.Series, pd.Series]:
    """
    Split time series into train and test sets.
    
    Args:
        y: Time series data
        test_size: Proportion of data for testing
    
    Returns:
        Tuple of (y_train, y_test)
    """
    split_point = int(len(y) * (1 - test_size))
    return y[:split_point], y[split_point:]


def fit_arima_model(
    y_train: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1)
) -> ARIMA:
    """
    Fit ARIMA model to training data.
    
    Args:
        y_train: Training time series
        order: ARIMA order (p, d, q)
    
    Returns:
        Fitted ARIMA model
    """
    model = ARIMA(y_train, order=order)
    return model.fit()


def fit_autoreg_model(
    y_train: pd.Series,
    lags: int = 24
) -> AutoReg:
    """
    Fit AutoReg model to training data.
    
    Args:
        y_train: Training time series
        lags: Number of lags to use
    
    Returns:
        Fitted AutoReg model
    """
    model = AutoReg(y_train, lags=lags)
    return model.fit()


def evaluate_forecast(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Evaluate forecast performance.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        model_name: Name of the model
    
    Returns:
        Dictionary of metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Directional accuracy (if trend is correct)
    y_true_diff = np.diff(y_true)
    y_pred_diff = np.diff(y_pred)
    direction_accuracy = np.mean(
        np.sign(y_true_diff) == np.sign(y_pred_diff)
    ) * 100
    
    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "Direction_Accuracy": direction_accuracy
    }
    
    print(f"\n{model_name} Performance:")
    print(f"  MAE:  {mae:.2f} µg/m³")
    print(f"  RMSE: {rmse:.2f} µg/m³")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  Direction Accuracy: {direction_accuracy:.2f}%")
    
    return metrics


def plot_time_series(
    y: pd.Series,
    title: str,
    filename: str,
    rolling_avg: int = 24
) -> None:
    """
    Plot time series with rolling average.
    
    Args:
        y: Time series data
        title: Plot title
        filename: Output filename
        rolling_avg: Window for rolling average
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(y.index, y.values, alpha=0.5, label="Hourly Readings", linewidth=0.8)
    ax.plot(y.index, y.rolling(rolling_avg).mean(), 
            label=f"{rolling_avg}-Hour Moving Average", linewidth=2, color='red')
    
    ax.set_xlabel("Date")
    ax.set_ylabel("PM2.5 Level (µg/m³)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()


def plot_acf_pacf(
    y: pd.Series,
    title_prefix: str,
    filename: str,
    lags: int = 48
) -> None:
    """
    Plot ACF and PACF.
    
    Args:
        y: Time series data
        title_prefix: Prefix for plot titles
        filename: Output filename
        lags: Number of lags to show
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # ACF
    plot_acf(y, lags=lags, ax=axes[0])
    axes[0].set_title(f"{title_prefix} - ACF (Autocorrelation Function)")
    axes[0].set_xlabel("Lag [hours]")
    axes[0].set_ylabel("Correlation Coefficient")
    
    # PACF
    plot_pacf(y, lags=lags, ax=axes[1])
    axes[1].set_title(f"{title_prefix} - PACF (Partial Autocorrelation Function)")
    axes[1].set_xlabel("Lag [hours]")
    axes[1].set_ylabel("Correlation Coefficient")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()


def plot_forecast_comparison(
    y_test: pd.Series,
    y_pred_arima: np.ndarray,
    y_pred_autoreg: np.ndarray,
    city: str,
    filename: str
) -> None:
    """
    Plot forecast comparison for ARIMA and AutoReg.
    
    Args:
        y_test: Actual test values
        y_pred_arima: ARIMA predictions
        y_pred_autoreg: AutoReg predictions
        city: City name
        filename: Output filename
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    indices = np.arange(len(y_test))
    
    ax.plot(indices, y_test.values, 'o-', label='Actual', linewidth=2, markersize=4)
    ax.plot(indices, y_pred_arima, 's--', label='ARIMA', linewidth=2, markersize=3, alpha=0.7)
    ax.plot(indices, y_pred_autoreg, '^--', label='AutoReg', linewidth=2, markersize=3, alpha=0.7)
    
    ax.set_xlabel("Time Step")
    ax.set_ylabel("PM2.5 Level (µg/m³)")
    ax.set_title(f"{city}: Forecast Comparison (ARIMA vs AutoReg)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()


def plot_residuals(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    filename: str
) -> None:
    """
    Plot residuals analysis.
    
    Args:
        y_test: Actual test values
        y_pred: Predictions
        model_name: Model name
        filename: Output filename
    """
    residuals = y_test.values - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    
    # Residuals over time
    axes[0, 0].plot(residuals, linewidth=1)
    axes[0, 0].axhline(y=0, color='r', linestyle='--')
    axes[0, 0].set_title(f"{model_name}: Residuals Over Time")
    axes[0, 0].set_ylabel("Residuals (µg/m³)")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Distribution of residuals
    axes[0, 1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title(f"{model_name}: Residual Distribution")
    axes[0, 1].set_xlabel("Residuals (µg/m³)")
    axes[0, 1].set_ylabel("Frequency")
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot")
    
    # ACF of residuals
    from statsmodels.graphics.tsaplots import plot_acf
    plot_acf(residuals, lags=20, ax=axes[1, 1])
    axes[1, 1].set_title(f"{model_name}: ACF of Residuals")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    plt.close()


def save_analysis_report(
    cities: List[str],
    metrics_arima: Dict[str, Dict[str, float]],
    metrics_autoreg: Dict[str, Dict[str, float]],
    summaries: Dict[str, pd.DataFrame],
    filename: str = "air_quality_report.json"
) -> None:
    """
    Save comprehensive analysis report.
    
    Args:
        cities: List of analyzed cities
        metrics_arima: ARIMA metrics by city
        metrics_autoreg: AutoReg metrics by city
        summaries: Statistical summaries by city
        filename: Output filename
    """
    report = {
        "analysis_date": datetime.now().isoformat(),
        "title": "Ghana Air Quality Analysis - Time Series Forecasting",
        "cities_analyzed": cities,
        "models": {
            "ARIMA": {
                "description": "AutoRegressive Integrated Moving Average",
                "order": "(1, 1, 1)"
            },
            "AutoReg": {
                "description": "Autoregressive model",
                "lags": 24
            }
        },
        "metrics_by_city": {
            "ARIMA": metrics_arima,
            "AutoReg": metrics_autoreg
        },
        "data_summaries": {
            city: summary.to_dict('records')
            for city, summary in summaries.items()
        }
    }
    
    with open(OUTPUT_DIR / filename, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n✓ Analysis report saved to {filename}")


def main():
    """Main execution pipeline."""
    print("=" * 70)
    print("AIR QUALITY ANALYSIS - GHANA (PM2.5 TIME SERIES FORECASTING)")
    print("=" * 70)
    
    # Configuration
    cities = ["Accra", "Kumasi", "Takoradi"]
    test_size = 0.2
    
    # Step 1: Generate data
    print("\n[1] Generating Ghana air quality data...")
    df_raw = generate_ghana_air_quality_data(days=365, cities=cities)
    print(f"    Generated {len(df_raw)} hourly readings for {len(cities)} cities")
    print(f"    Date range: {df_raw['datetime'].min()} to {df_raw['datetime'].max()}")
    
    # Save raw data
    df_raw.to_csv(OUTPUT_DIR / "raw_air_quality_data.csv", index=False)
    print(f"    ✓ Raw data saved")
    
    # Step 2: Prepare data
    print("\n[2] Preparing time series data...")
    time_series = {}
    summaries = {}
    
    for city in cities:
        y, summary = prepare_time_series(df_raw, city)
        time_series[city] = y
        summaries[city] = summary
        print(f"    {city}: {len(y)} readings, Mean PM2.5: {y.mean():.2f} µg/m³")
    
    # Step 3: Visualizations
    print("\n[3] Creating time series visualizations...")
    for city in cities:
        y = time_series[city]
        plot_time_series(
            y, 
            f"{city}: PM2.5 Levels (7-Day Rolling Average)",
            f"timeseries_{city.lower()}.png",
            rolling_avg=168
        )
        print(f"    ✓ {city} time series plot saved")
    
    # Step 4: ACF/PACF plots
    print("\n[4] Creating ACF/PACF plots...")
    for city in cities:
        y = time_series[city]
        plot_acf_pacf(
            y,
            f"{city} PM2.5 Readings",
            f"acf_pacf_{city.lower()}.png",
            lags=48
        )
        print(f"    ✓ {city} ACF/PACF plots saved")
    
    # Step 5: Split data
    print("\n[5] Splitting data into train/test sets...")
    train_test_data = {}
    for city in cities:
        y_train, y_test = split_train_test(time_series[city], test_size=test_size)
        train_test_data[city] = (y_train, y_test)
        print(f"    {city}: Train={len(y_train)}, Test={len(y_test)}")
    
    # Step 6: ARIMA models
    print("\n[6] Fitting ARIMA models...")
    metrics_arima = {}
    predictions_arima = {}
    
    for city in cities:
        y_train, y_test = train_test_data[city]
        model_arima = fit_arima_model(y_train)
        y_pred_arima = model_arima.fittedvalues
        y_pred_test_arima = model_arima.forecast(steps=len(y_test))
        
        predictions_arima[city] = y_pred_test_arima
        metrics_arima[city] = evaluate_forecast(y_test, y_pred_test_arima, f"{city} ARIMA")
    
    # Step 7: AutoReg models
    print("\n[7] Fitting AutoReg models...")
    metrics_autoreg = {}
    predictions_autoreg = {}
    
    for city in cities:
        y_train, y_test = train_test_data[city]
        model_autoreg = fit_autoreg_model(y_train, lags=24)
        y_pred_autoreg = model_autoreg.fittedvalues
        y_pred_test_autoreg = model_autoreg.predict(start=len(y_train), end=len(y_train)+len(y_test)-1)
        
        predictions_autoreg[city] = y_pred_test_autoreg.values
        metrics_autoreg[city] = evaluate_forecast(y_test, y_pred_test_autoreg.values, f"{city} AutoReg")
    
    # Step 8: Forecast comparison plots
    print("\n[8] Creating forecast comparison plots...")
    for city in cities:
        y_train, y_test = train_test_data[city]
        plot_forecast_comparison(
            y_test,
            predictions_arima[city],
            predictions_autoreg[city],
            city,
            f"forecast_comparison_{city.lower()}.png"
        )
        print(f"    ✓ {city} forecast comparison plot saved")
    
    # Step 9: Residual plots
    print("\n[9] Creating residual analysis plots...")
    for city in cities:
        y_train, y_test = train_test_data[city]
        
        # ARIMA residuals
        plot_residuals(
            y_test,
            predictions_arima[city],
            "ARIMA",
            f"residuals_arima_{city.lower()}.png"
        )
        
        # AutoReg residuals
        plot_residuals(
            y_test,
            predictions_autoreg[city],
            "AutoReg",
            f"residuals_autoreg_{city.lower()}.png"
        )
        print(f"    ✓ {city} residual plots saved")
    
    # Step 10: Save predictions
    print("\n[10] Saving predictions...")
    for city in cities:
        y_train, y_test = train_test_data[city]
        predictions_df = pd.DataFrame({
            "actual_pm25": y_test.values,
            "arima_pred": predictions_arima[city],
            "autoreg_pred": predictions_autoreg[city],
            "arima_error": y_test.values - predictions_arima[city],
            "autoreg_error": y_test.values - predictions_autoreg[city]
        })
        predictions_df.to_csv(OUTPUT_DIR / f"predictions_{city.lower()}.csv", index=False)
    print(f"    ✓ Predictions saved for all cities")
    
    # Step 11: Save report
    print("\n[11] Generating analysis report...")
    save_analysis_report(cities, metrics_arima, metrics_autoreg, summaries)
    
    # Summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\nAll outputs saved to: {OUTPUT_DIR.absolute()}")
    print("\nGenerated files:")
    for file in sorted(OUTPUT_DIR.glob("*")):
        print(f"  • {file.name}")
    
    return metrics_arima, metrics_autoreg


if __name__ == "__main__":
    metrics_arima, metrics_autoreg = main()
