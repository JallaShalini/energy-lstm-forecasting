# Energy Consumption Forecasting using LSTM

## Project Overview
Accurate energy consumption forecasting is essential for efficient power generation, load balancing, and cost optimization.  
This project implements an **end-to-end time series forecasting pipeline** using a **sequence-to-sequence LSTM model** to predict **household energy consumption for the next 24 hours** based on historical usage patterns.

The solution follows real-world machine learning practices including:
- Chronological data splitting
- Feature engineering
- Sliding window generation
- Model training with early stopping
- Residual-based evaluation
- Docker-based reproducibility

---

## Dataset
**Source:**  
UCI Machine Learning Repository – *Individual Household Electric Power Consumption Dataset*

**Description:**
- Minute-level household electricity usage
- Aggregated to **hourly energy consumption**
- Time range spans multiple years
- Contains missing values handled via forward fill

---

## Project Folder Structure
```text
energy-lstm-forecasting/
│
├── data/
│   ├── raw/                  # Original dataset
│   ├── processed/            # Cleaned, scaled, windowed data
│   └── external/             # Holiday calendar
│
├── notebooks/
│   └── 01_energy_lstm_forecasting.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── window_generator.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
│
├── models/
│   ├── lstm_seq2seq.h5
│   └── scaler.pkl
│
├── reports/
│   ├── figures/
│   └── metrics.txt
│
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── start_jupyter.sh
│
├── requirements.txt
├── README.md
└── .gitignore