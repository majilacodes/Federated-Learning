"""
Federated Learning Client 2
This client connects to the server and trains on client2-data.csv
"""
import flwr as fl
import numpy as np
import pandas as pd
import pickle
import xgboost as xgb
from typing import Dict, List, Tuple, Optional
from model_utils import load_label_encoders, prepare_features_for_training, get_model_params, create_model_from_params
import warnings
warnings.filterwarnings('ignore')

class FlowerClient(fl.client.NumPyClient):
    """Flower client for federated learning"""
    
    def __init__(self, client_id: int, data_file: str):
        self.client_id = client_id
        self.data_file = data_file
        self.model = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.feature_columns = None
        self.label_encoders = None
        self.model_trained_this_round = False  # Track if model was trained in current round
        
        # Load data
        self.load_data()
        
        # Initialize model
        self.initialize_model()
    
    def load_data(self):
        """Load and prepare training data"""
        print(f"\n[Client {self.client_id}] Loading data from {self.data_file}...")
        try:
            df = pd.read_csv(self.data_file)
            print(f"[Client {self.client_id}] Loaded {len(df)} rows")
            
            # Load label encoders
            try:
                self.label_encoders = load_label_encoders()
            except FileNotFoundError:
                print(f"[Client {self.client_id}] Creating new label encoders...")
                self.create_label_encoders(df)
            
            # Prepare features
            X, y, feature_cols = prepare_features_for_training(df, self.label_encoders)
            X_values = X.values
            y_values = y.values
            
            # Split into train and validation sets (80/20 split)
            from sklearn.model_selection import train_test_split
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_values, y_values, test_size=0.2, random_state=42
            )
            self.feature_columns = feature_cols
            
            print(f"[Client {self.client_id}] Prepared {len(self.X_train)} samples for training, {len(self.X_val)} for validation")
            
        except Exception as e:
            print(f"[Client {self.client_id}] Error loading data: {e}")
            raise
    
    def create_label_encoders(self, df: pd.DataFrame):
        """Create label encoders if they don't exist"""
        from sklearn.preprocessing import LabelEncoder
        
        categorical_cols = ['State', 'District', 'Market', 'Commodity']
        self.label_encoders = {}
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = df[col].astype(str)
                le.fit(df[col].unique())
                self.label_encoders[col] = le
        
        # Save encoders
        with open('label_encoders.pkl', 'wb') as f:
            pickle.dump(self.label_encoders, f)
        print(f"[Client {self.client_id}] Created and saved label encoders")
    
    def initialize_model(self):
        """Initialize the XGBoost model"""
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
    
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Return model parameters as a list of NumPy arrays"""
        # For XGBoost, we need to extract parameters differently
        # Convert model to a format that can be serialized
        model_params = get_model_params(self.model)
        
        # Convert to NumPy arrays for Flower
        # We'll use feature importance and model parameters
        params = []
        params.append(np.array(model_params['feature_importance'], dtype=np.float32))
        params.append(np.array([model_params['n_estimators']], dtype=np.float32))
        params.append(np.array([model_params['max_depth']], dtype=np.float32))
        params.append(np.array([model_params['learning_rate']], dtype=np.float32))
        
        return params
    
    def set_parameters(self, parameters: List[np.ndarray]):
        """Update model parameters from server"""
        # Extract parameters
        if len(parameters) >= 4:
            feature_importance = parameters[0]
            n_estimators = int(parameters[1][0])
            max_depth = int(parameters[2][0])
            learning_rate = float(parameters[3][0])
            
            # Update model parameters
            self.model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=42,
                n_jobs=-1
            )
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model on local data"""
        round_num = config.get("round", 0)
        print(f"\n[Client {self.client_id}] Round {round_num}: Starting local training...")
        
        # Set parameters from server
        self.set_parameters(parameters)
        self.model_trained_this_round = False
        
        # Train the model
        try:
            self.model.fit(
                self.X_train,
                self.y_train,
                eval_set=[(self.X_train, self.y_train), (self.X_val, self.y_val)],
                verbose=False
            )
            
            # Mark model as trained for this round
            self.model_trained_this_round = True
            
            # Calculate training metrics
            train_pred = self.model.predict(self.X_train)
            train_mae = np.mean(np.abs(train_pred - self.y_train))
            train_rmse = np.sqrt(np.mean((train_pred - self.y_train) ** 2))
            
            # Also calculate validation metrics for comparison
            val_pred = self.model.predict(self.X_val)
            val_mae = np.mean(np.abs(val_pred - self.y_val))
            val_rmse = np.sqrt(np.mean((val_pred - self.y_val) ** 2))
            
            print(f"[Client {self.client_id}] Round {round_num}: Training complete")
            print(f"[Client {self.client_id}] Train - MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}")
            print(f"[Client {self.client_id}] Val   - MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}")
            
            # Return updated parameters
            updated_params = self.get_parameters(config)
            
            return updated_params, len(self.X_train), {
                "mae": float(train_mae),
                "rmse": float(train_rmse),
                "val_mae": float(val_mae),
                "val_rmse": float(val_rmse),
                "client_id": self.client_id
            }
        except Exception as e:
            print(f"[Client {self.client_id}] Error during training: {e}")
            # Return current parameters even if training fails
            return self.get_parameters(config), len(self.X_train), {"error": str(e)}
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        """Evaluate the model on local validation data"""
        round_num = config.get("round", 0)
        print(f"[Client {self.client_id}] Round {round_num}: Evaluating...")
        
        # Check if model was already trained in fit() for this round
        # If so, reuse it instead of retraining
        if self.model_trained_this_round and (hasattr(self.model, 'booster_') and self.model.booster_ is not None):
            # Model was trained in fit(), reuse it
            print(f"[Client {self.client_id}] Using model trained in fit() for evaluation")
        else:
            # Model not trained yet, need to train it first
            # This shouldn't happen if fit() was called first, but handle it gracefully
            print(f"[Client {self.client_id}] Model not trained yet, training for evaluation...")
            self.set_parameters(parameters)
            self.model.fit(
                self.X_train,
                self.y_train,
                verbose=False
            )
            self.model_trained_this_round = True
        
        # Evaluate on validation set
        try:
            predictions = self.model.predict(self.X_val)
            mae = np.mean(np.abs(predictions - self.y_val))
            rmse = np.sqrt(np.mean((predictions - self.y_val) ** 2))
            
            print(f"[Client {self.client_id}] Evaluation (on validation set) - MAE: {mae:.2f}, RMSE: {rmse:.2f}")
            
            return float(rmse), len(self.X_val), {
                "mae": float(mae),
                "rmse": float(rmse),
                "client_id": self.client_id
            }
        except Exception as e:
            print(f"[Client {self.client_id}] Error during evaluation: {e}")
            import traceback
            traceback.print_exc()
            return float('inf'), len(self.X_val), {"error": str(e)}

def main():
    """Start the client"""
    import sys
    
    # Get server address from command line or use default
    if len(sys.argv) > 1:
        server_address = sys.argv[1]
    else:
        server_address = "localhost:8080"
        print("Warning: No server address provided. Using default: localhost:8080")
        print("Usage: python client2.py SERVER_ADDRESS")
        print("  Example (local IP): python client2.py 192.168.1.100:8080")
        print("  Example (ngrok): python client2.py 0.tcp.ngrok.io:12345")
    
    # Parse server address
    if ':' not in server_address:
        server_address = f"{server_address}:8080"
    
    print("=" * 60)
    print("Federated Learning Client 2 - Crop Price Prediction")
    print("=" * 60)
    
    # Detect connection type
    if 'ngrok' in server_address.lower() or 'tcp.ngrok' in server_address.lower():
        print(f"🌐 Connecting via NGROK: {server_address}")
    else:
        print(f"🔗 Connecting via LOCAL NETWORK: {server_address}")
    
    print(f"Training on: client2-data.csv")
    print()
    
    # Create client
    client = FlowerClient(client_id=2, data_file="client2-data.csv")
    
    # Start Flower client
    try:
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client
        )
    except Exception as e:
        print(f"\n❌ Connection failed: {e}")
        print("\nTroubleshooting:")
        print("  1. Check if server is running")
        print("  2. Verify server address is correct")
        print("  3. Ensure network connectivity")
        if 'ngrok' not in server_address.lower():
            print("  4. Try using ngrok if on different networks")
        sys.exit(1)

if __name__ == "__main__":
    main()

