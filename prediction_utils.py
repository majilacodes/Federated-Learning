"""
Utility functions for making predictions with the federated learning model
"""
import pickle
import pandas as pd
import numpy as np
import xgboost as xgb
from model_utils import load_label_encoders
from typing import Tuple, Optional

def load_global_model():
    """Load the global federated learning model"""
    try:
        with open('xgboost_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
            return model_data['model'], model_data.get('features', [])
    except FileNotFoundError:
        return None, None

def prepare_prediction_features(state: str, district: str, market: str, commodity: str,
                                 date_str: str, min_price: Optional[float] = None,
                                 max_price: Optional[float] = None,
                                 historical_data: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, dict]:
    """
    Prepare features for prediction
    
    Returns:
        features DataFrame and metadata dict
    """
    # Load label encoders
    try:
        label_encoders = load_label_encoders()
    except FileNotFoundError:
        raise ValueError("Label encoders not found. Please train the model first.")
    
    # Parse date
    try:
        if '/' in date_str:
            pred_date = pd.to_datetime(date_str, format='%d/%m/%Y')
        else:
            pred_date = pd.to_datetime(date_str)
    except:
        raise ValueError("Invalid date format. Use 'YYYY-MM-DD' or 'DD/MM/YYYY'")
    
    # Encode categorical inputs
    try:
        state_enc = label_encoders['State'].transform([str(state)])[0]
        district_enc = label_encoders['District'].transform([str(district)])[0]
        market_enc = label_encoders['Market'].transform([str(market)])[0]
        commodity_enc = label_encoders['Commodity'].transform([str(commodity)])[0]
    except Exception as e:
        raise ValueError(f"Unknown state/district/market/commodity: {e}")
    
    # Extract date features
    year = pred_date.year
    month = pred_date.month
    day = pred_date.day
    day_of_week = pred_date.dayofweek
    week_of_year = pred_date.isocalendar()[1]
    
    # Calculate lag and MA features from historical data
    if historical_data is not None and len(historical_data) > 0:
        # Filter historical data for this combination
        hist = historical_data[
            (historical_data['State'] == state_enc) &
            (historical_data['District'] == district_enc) &
            (historical_data['Market'] == market_enc) &
            (historical_data['Commodity'] == commodity_enc)
        ].sort_values('Arrival_Date')
        
        if len(hist) == 0:
            # Use overall historical data
            hist = historical_data.copy()
        
        # Calculate lag and moving average features
        recent_prices = hist['Modal_Price'].tail(30).values if 'Modal_Price' in hist.columns else []
        
        modal_price_lag_1 = recent_prices[-1] if len(recent_prices) >= 1 else hist['Modal_Price'].mean() if 'Modal_Price' in hist.columns else 1000
        modal_price_lag_7 = recent_prices[-7] if len(recent_prices) >= 7 else hist['Modal_Price'].mean() if 'Modal_Price' in hist.columns else 1000
        modal_price_lag_30 = recent_prices[0] if len(recent_prices) >= 30 else hist['Modal_Price'].mean() if 'Modal_Price' in hist.columns else 1000
        modal_price_ma_7 = recent_prices[-7:].mean() if len(recent_prices) >= 7 else hist['Modal_Price'].mean() if 'Modal_Price' in hist.columns else 1000
        modal_price_ma_30 = recent_prices.mean() if len(recent_prices) > 0 else hist['Modal_Price'].mean() if 'Modal_Price' in hist.columns else 1000
        
        # Get min and max price estimates
        if min_price is None:
            min_price = hist['Min_Price'].tail(30).mean() if 'Min_Price' in hist.columns else 800
        if max_price is None:
            max_price = hist['Max_Price'].tail(30).mean() if 'Max_Price' in hist.columns else 1200
    else:
        # Use default values if no historical data
        modal_price_lag_1 = modal_price_lag_7 = modal_price_lag_30 = 1000
        modal_price_ma_7 = modal_price_ma_30 = 1000
        if min_price is None:
            min_price = 800
        if max_price is None:
            max_price = 1200
    
    # Create feature vector
    features = pd.DataFrame({
        'State': [state_enc],
        'District': [district_enc],
        'Market': [market_enc],
        'Commodity': [commodity_enc],
        'Min_Price': [min_price],
        'Max_Price': [max_price],
        'Year': [year],
        'Month': [month],
        'Day': [day],
        'Day_of_Week': [day_of_week],
        'Week_of_Year': [week_of_year],
        'Modal_Price_Lag_1': [modal_price_lag_1],
        'Modal_Price_Lag_7': [modal_price_lag_7],
        'Modal_Price_Lag_30': [modal_price_lag_30],
        'Modal_Price_MA_7': [modal_price_ma_7],
        'Modal_Price_MA_30': [modal_price_ma_30]
    })
    
    metadata = {
        'state_enc': state_enc,
        'district_enc': district_enc,
        'market_enc': market_enc,
        'commodity_enc': commodity_enc,
        'date': pred_date
    }
    
    return features, metadata

def predict_price(state: str, district: str, market: str, commodity: str,
                  date_str: str, min_price: Optional[float] = None,
                  max_price: Optional[float] = None,
                  historical_data: Optional[pd.DataFrame] = None) -> Tuple[float, dict]:
    """
    Make price prediction using the global model
    
    Returns:
        predicted_price, metadata dict
    """
    # Load model
    model, feature_columns = load_global_model()
    if model is None:
        raise ValueError("Model not found. Please train the model first.")
    
    # Prepare features
    features, metadata = prepare_prediction_features(
        state, district, market, commodity, date_str,
        min_price, max_price, historical_data
    )
    
    # Make prediction
    try:
        prediction = model.predict(features)[0]
    except Exception as e:
        # Try alternative prediction methods
        try:
            dmatrix = xgb.DMatrix(features)
            prediction = model.predict(dmatrix)[0]
        except:
            try:
                booster = model.get_booster()
                dmatrix = xgb.DMatrix(features)
                prediction = booster.predict(dmatrix)[0]
            except:
                # Fallback
                prediction = 1000.0
                metadata['error'] = str(e)
    
    return float(prediction), metadata

