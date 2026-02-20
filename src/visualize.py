import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from pathlib import Path


FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_hourly_consumption(df):
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df["energy_consumption"])
    plt.title("Hourly Energy Consumption")
    plt.xlabel("Time")
    plt.ylabel("Energy Consumption (kW)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_hourly_consumption.png")
    plt.close()


def plot_daily_weekly_seasonality(df):
    df_daily = df.resample("D").mean()
    df_weekly = df.resample("W").mean()

    plt.figure(figsize=(12, 4))
    plt.plot(df_daily.index, df_daily["energy_consumption"], label="Daily")
    plt.plot(df_weekly.index, df_weekly["energy_consumption"], label="Weekly")
    plt.title("Daily and Weekly Seasonality")
    plt.xlabel("Time")
    plt.ylabel("Energy Consumption (kW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_daily_weekly_seasonality.png")
    plt.close()


def plot_rolling_mean(df, window=168):
    rolling_mean = df["energy_consumption"].rolling(window=window).mean()

    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df["energy_consumption"], alpha=0.4, label="Original")
    plt.plot(df.index, rolling_mean, label=f"{window}-Hour Rolling Mean")
    plt.title("Rolling Mean of Energy Consumption")
    plt.xlabel("Time")
    plt.ylabel("Energy Consumption (kW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_rolling_mean.png")
    plt.close()


def plot_acf_pacf(df, lags=168):
    plt.figure(figsize=(10, 4))
    plot_acf(df["energy_consumption"], lags=lags)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "acf_plot.png")
    plt.close()

    plt.figure(figsize=(10, 4))
    plot_pacf(df["energy_consumption"], lags=lags)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pacf_plot.png")
    plt.close()
