import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.data_loader import DataLoader
from src.data.feature_engineering import FeatureEngineer

def test_pipeline():
    print("Testing Data Pipeline...")
    
    # 1. Load Data
    loader = DataLoader()
    df = loader.load_data()
    print(f"Data Loaded. Shape: {df.shape}")
    
    if df.empty:
        print("ERROR: Dataframe is empty.")
        return

    # 2. Feature Engineering
    fe = FeatureEngineer(df)
    df = fe.add_technical_indicators()
    df = fe.normalize_data()
    
    print(f"Features Added. Shape: {df.shape}")
    print("Columns:", df.columns.tolist())

    # 3. Verification
    required_cols = ['MACD', 'RSI', 'BB_Upper', 'Norm_Price']
    missing = [col for col in required_cols if col not in df.columns]
    
    if missing:
        print(f"ERROR: Missing columns: {missing}")
    else:
        print("SUCCESS: All required columns present.")
        
    # Check for NaNs
    if df[required_cols].isnull().values.any():
        print("WARNING: NaNs found in processed data (expected for first few rows due to windowing if not filled).")
        print(df[required_cols].head())
    else:
        print("SUCCESS: No NaNs in required columns.")

if __name__ == "__main__":
    test_pipeline()
