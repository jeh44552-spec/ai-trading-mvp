from stable_baselines3 import PPO
import os

class AgentFactory:
    @staticmethod
    def create_agent(model_type, env, verbose=1, tensorboard_log=None):
        """
        Creates a PPO agent based on the model type (A, B, C).
        """
        # Default Hyperparameters
        hyperparams = {
            'policy': 'MlpPolicy',
            'env': env,
            'verbose': verbose,
            'tensorboard_log': tensorboard_log,
            'device': 'auto'
        }

        if model_type == 'A': # Short-term (High Volatility Adaptation)
            hyperparams.update({
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'gamma': 0.95, # Focus on short-term rewards
                'ent_coef': 0.01 # Explore more
            })
        
        elif model_type == 'B': # Medium-term (Balanced)
            hyperparams.update({
                'learning_rate': 2.5e-4,
                'n_steps': 2048,
                'batch_size': 128,
                'gamma': 0.99,
                'ent_coef': 0.005
            })
            
        elif model_type == 'C': # Long-term (Stability)
            hyperparams.update({
                'learning_rate': 1e-4,
                'n_steps': 4096,
                'batch_size': 256,
                'gamma': 0.995, # Focus on long-term rewards
                'ent_coef': 0.001 # Exploit more
            })
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        return PPO(**hyperparams)

    @staticmethod
    def save_agent(model, path):
        model.save(path)
        print(f"Model saved to {path}")

    @staticmethod
    def load_agent(path, env=None):
        if os.path.exists(path + ".zip"):
            return PPO.load(path, env=env)
        else:
            raise FileNotFoundError(f"Model file not found: {path}")
