import sys
import os
import pandas as pd
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.data.data_loader import DataLoader
from src.data.feature_engineering import FeatureEngineer
from src.data.preprocessor import DataPreprocessor
from src.env.krx_env import KRXTradingEnv
from src.models.agent import AgentFactory

def train_model(model_type, df, total_timesteps=10000):
    print(f"\n=== Training Model {model_type} ===")
    
    # 1. Setup Environment
    # Wrap in Monitor for logging
    log_dir = f"./logs/{model_type}/"
    os.makedirs(log_dir, exist_ok=True)
    
    env = KRXTradingEnv(df)
    env = Monitor(env, log_dir)
    
    # 2. Create Agent
    tensorboard_log = "./tensorboard_logs/"
    agent = AgentFactory.create_agent(model_type, env, tensorboard_log=tensorboard_log)
    
    # 3. Setup Callback (Save best model)
    save_path = f"./models/saved_models/{model_type}/"
    os.makedirs(save_path, exist_ok=True)
    
    eval_callback = EvalCallback(
        env, 
        best_model_save_path=save_path,
        log_path=log_dir, 
        eval_freq=1000,
        deterministic=True, 
        render=False
    )
    
    # 4. Train
    agent.learn(total_timesteps=total_timesteps, callback=eval_callback)
    
    # 5. Save Final Model
    final_path = os.path.join(save_path, "final_model")
    AgentFactory.save_agent(agent, final_path)
    print(f"Training Complete for Model {model_type}")

def main():
    # 1. Load & Preprocess Data
    loader = DataLoader()
    raw_df = loader.load_data() # Synthetic for now
    
    # Feature Engineering
    fe = FeatureEngineer(raw_df)
    df = fe.add_technical_indicators()
    
    # Advanced Preprocessing
    preprocessor = DataPreprocessor(df)
    df = preprocessor.add_advanced_features()
    df = preprocessor.apply_stationarity()
    
    # Fit Scaler (Using full data for simplicity in MVP, ideally split)
    # In real scenario, fit on Train set only
    features = ['MACD', 'RSI', 'BB_Position', 'MA_Alignment', 'Log_Return']
    preprocessor.fit_scaler(features)
    preprocessor.save_scaler('global_scaler.pkl')
    df = preprocessor.transform_data(features)
    
    # Drop NaNs
    df.dropna(inplace=True)
    
    # 2. Split Data (Simulated for MVP)
    # Model A: Last 500 days
    # Model B: Last 1500 days
    # Model C: Full Data
    
    df_a = df.tail(500)
    df_b = df.tail(1500)
    df_c = df
    
    # 3. Train Models
    # Short run for verification
    TIMESTEPS = 100000
    
    train_model('A', df_a, total_timesteps=TIMESTEPS)
    train_model('B', df_b, total_timesteps=TIMESTEPS)
    train_model('C', df_c, total_timesteps=TIMESTEPS)

if __name__ == "__main__":
    main()
