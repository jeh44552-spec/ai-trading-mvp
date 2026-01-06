import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.preprocessor import DataPreprocessor

def test_preprocessor():
    print("Testing Data Preprocessor...")
    
    # 1. Generate Synthetic Data
    dates = pd.date_range(start='2020-01-01', periods=200)
    df = pd.DataFrame({
        'Date': dates,
        'Close': np.random.uniform(10000, 20000, 200),
        'Volume': np.random.uniform(100000, 500000, 200),
        'Foreigner_Net': np.random.uniform(-1000, 1000, 200),
        'Institution_Net': np.random.uniform(-1000, 1000, 200)
    })
    df.set_index('Date', inplace=True)
    
    # 2. Initialize Preprocessor
    processor = DataPreprocessor(df)
    
    # 3. Add Features
    df = processor.add_advanced_features()
    print("Advanced Features Added.")
    
    # Check new columns
    expected_cols = ['MA_Alignment', 'MACD_Div', 'RSI', 'BB_Position', 'Foreigner_Energy']
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        return

    # 4. Stationarity
    df = processor.apply_stationarity()
    if 'Log_Return' not in df.columns:
        print("ERROR: Log_Return missing.")
        return
    print("Stationarity Applied.")

    # 5. Scaler Test
    features_to_scale = ['RSI', 'BB_Position', 'MA_Alignment']
    processor.fit_scaler(features_to_scale)
    processor.save_scaler('test_scaler.pkl')
    
    # Load new instance
    processor2 = DataPreprocessor(df)
    processor2.load_scaler('test_scaler.pkl')
    df_scaled = processor2.transform_data(features_to_scale)
    
    if 'S_RSI' in df_scaled.columns:
        print("SUCCESS: Scaler loaded and data transformed.")
    else:
        print("ERROR: Scaled columns missing.")
        
    # Clean up
    if os.path.exists('test_scaler.pkl'):
        os.remove('test_scaler.pkl')

if __name__ == "__main__":
    test_preprocessor()
