"""
Energy Demand Forecasting Models
Advanced ML models for smart grid demand prediction
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from prophet import Prophet
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings('ignore')

class EnergyDemandForecaster:
    """Advanced energy demand forecasting system"""
    
    def __init__(self):
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Model storage
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        
        # Model configurations
        self.model_configs = {
            'prophet': {
                'seasonality_mode': 'multiplicative',
                'yearly_seasonality': True,
                'weekly_seasonality': True,
                'daily_seasonality': True,
                'changepoint_prior_scale': 0.05
            },
            'lstm': {
                'sequence_length': 168,  # 1 week of hourly data
                'units': [128, 64, 32],
                'dropout': 0.2,
                'epochs': 100,
                'batch_size': 32
            },
            'random_forest': {
                'n_estimators': 200,
                'max_depth': 15,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42
            },
            'gradient_boosting': {
                'n_estimators': 200,
                'learning_rate': 0.1,
                'max_depth': 8,
                'random_state': 42
            }
        }
    
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for demand forecasting"""
        try:
            df = data.copy()
            
            # Ensure datetime index
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            
            # Time-based features
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['day_of_year'] = df.index.dayofyear
            df['month'] = df.index.month
            df['quarter'] = df.index.quarter
            df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
            
            # Cyclical encoding for time features
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            
            # Lag features
            for lag in [1, 24, 168]:  # 1 hour, 1 day, 1 week
                if 'demand' in df.columns:
                    df[f'demand_lag_{lag}'] = df['demand'].shift(lag)
            
            # Rolling statistics
            if 'demand' in df.columns:
                for window in [24, 168]:  # 1 day, 1 week
                    df[f'demand_rolling_mean_{window}'] = df['demand'].rolling(window=window).mean()
                    df[f'demand_rolling_std_{window}'] = df['demand'].rolling(window=window).std()
                    df[f'demand_rolling_min_{window}'] = df['demand'].rolling(window=window).min()
                    df[f'demand_rolling_max_{window}'] = df['demand'].rolling(window=window).max()
            
            # Weather impact features
            if 'temperature' in df.columns:
                df['temperature_squared'] = df['temperature'] ** 2
                df['cooling_degree_days'] = np.maximum(df['temperature'] - 18, 0)  # Base 18°C
                df['heating_degree_days'] = np.maximum(18 - df['temperature'], 0)
                
                # Temperature lag features
                for lag in [1, 24]:
                    df[f'temperature_lag_{lag}'] = df['temperature'].shift(lag)
            
            if 'humidity' in df.columns:
                df['humidity_squared'] = df['humidity'] ** 2
                df['heat_index'] = self._calculate_heat_index(df.get('temperature', 20), df['humidity'])
            
            # Economic indicators (if available)
            if 'electricity_price' in df.columns:
                df['price_lag_1'] = df['electricity_price'].shift(1)
                df['price_rolling_mean_24'] = df['electricity_price'].rolling(window=24).mean()
            
            # Holiday indicators
            df['is_holiday'] = self._get_holiday_indicator(df.index)
            
            # Industrial activity indicators
            df['is_business_hour'] = ((df['hour'] >= 8) & (df['hour'] <= 18) & (df['day_of_week'] < 5)).astype(int)
            
            # Remove rows with NaN values created by lag features
            df = df.dropna()
            
            self.logger.info(f"Prepared {len(df)} samples with {len(df.columns)} features")
            return df
            
        except Exception as e:
            self.logger.error(f"Error preparing features: {str(e)}")
            raise
    
    def train_prophet_model(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Train Prophet model for demand forecasting"""
        try:
            # Prepare data for Prophet
            prophet_data = data.reset_index()[['timestamp', 'demand']].rename(
                columns={'timestamp': 'ds', 'demand': 'y'}
            )
            
            # Initialize Prophet model
            model = Prophet(**self.model_configs['prophet'])
            
            # Add custom seasonalities
            model.add_seasonality(name='hourly', period=24/24, fourier_order=10)
            
            # Add regressors if available
            if 'temperature' in data.columns:
                model.add_regressor('temperature')
                prophet_data['temperature'] = data['temperature'].values
            
            if 'humidity' in data.columns:
                model.add_regressor('humidity')
                prophet_data['humidity'] = data['humidity'].values
            
            # Fit model
            model.fit(prophet_data)
            
            # Store model
            self.models['prophet'] = model
            
            # Evaluate model
            forecast = model.predict(prophet_data)
            mae = mean_absolute_error(prophet_data['y'], forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(prophet_data['y'], forecast['yhat']))
            r2 = r2_score(prophet_data['y'], forecast['yhat'])
            
            metrics = {
                'model_type': 'prophet',
                'mae': mae,
                'rmse': rmse,
                'r2_score': r2,
                'training_samples': len(prophet_data)
            }
            
            self.logger.info(f"Prophet model trained - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error training Prophet model: {str(e)}")
            raise
    
    def train_lstm_model(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Train LSTM model for demand forecasting"""
        try:
            # Prepare features
            feature_cols = [col for col in data.columns if col != 'demand']
            self.feature_columns = feature_cols
            
            X = data[feature_cols].values
            y = data['demand'].values
            
            # Scale features
            scaler_X = MinMaxScaler()
            scaler_y = MinMaxScaler()
            
            X_scaled = scaler_X.fit_transform(X)
            y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
            
            # Store scalers
            self.scalers['lstm_X'] = scaler_X
            self.scalers['lstm_y'] = scaler_y
            
            # Create sequences
            X_seq, y_seq = self._create_sequences(X_scaled, y_scaled, self.model_configs['lstm']['sequence_length'])
            
            # Split data
            train_size = int(0.8 * len(X_seq))
            X_train, X_test = X_seq[:train_size], X_seq[train_size:]
            y_train, y_test = y_seq[:train_size], y_seq[train_size:]
            
            # Build LSTM model
            model = Sequential()
            
            # First LSTM layer
            model.add(LSTM(
                self.model_configs['lstm']['units'][0],
                return_sequences=True,
                input_shape=(X_seq.shape[1], X_seq.shape[2])
            ))
            model.add(Dropout(self.model_configs['lstm']['dropout']))
            
            # Second LSTM layer
            model.add(LSTM(
                self.model_configs['lstm']['units'][1],
                return_sequences=True
            ))
            model.add(Dropout(self.model_configs['lstm']['dropout']))
            
            # Third LSTM layer
            model.add(LSTM(self.model_configs['lstm']['units'][2]))
            model.add(Dropout(self.model_configs['lstm']['dropout']))
            
            # Output layer
            model.add(Dense(1))
            
            # Compile model
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            # Train model
            history = model.fit(
                X_train, y_train,
                epochs=self.model_configs['lstm']['epochs'],
                batch_size=self.model_configs['lstm']['batch_size'],
                validation_data=(X_test, y_test),
                verbose=0
            )
            
            # Store model
            self.models['lstm'] = model
            
            # Evaluate model
            y_pred_scaled = model.predict(X_test)
            y_pred = scaler_y.inverse_transform(y_pred_scaled)
            y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1))
            
            mae = mean_absolute_error(y_test_original, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))
            r2 = r2_score(y_test_original, y_pred)
            
            metrics = {
                'model_type': 'lstm',
                'mae': mae,
                'rmse': rmse,
                'r2_score': r2,
                'training_samples': len(X_train),
                'validation_samples': len(X_test),
                'final_train_loss': history.history['loss'][-1],
                'final_val_loss': history.history['val_loss'][-1]
            }
            
            self.logger.info(f"LSTM model trained - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error training LSTM model: {str(e)}")
            raise
    
    def train_ensemble_models(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Train ensemble of traditional ML models"""
        try:
            # Prepare features
            feature_cols = [col for col in data.columns if col != 'demand']
            X = data[feature_cols]
            y = data['demand']
            
            # Split data
            train_size = int(0.8 * len(data))
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            self.scalers['ensemble'] = scaler
            self.feature_columns = feature_cols.tolist()
            
            models_to_train = {
                'random_forest': RandomForestRegressor(**self.model_configs['random_forest']),
                'gradient_boosting': GradientBoostingRegressor(**self.model_configs['gradient_boosting'])
            }
            
            ensemble_metrics = {}
            
            for model_name, model in models_to_train.items():
                # Train model
                if model_name == 'random_forest':
                    # Random Forest doesn't need scaled features
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                else:
                    # Other models use scaled features
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                
                # Store model
                self.models[model_name] = model
                
                # Calculate metrics
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                ensemble_metrics[model_name] = {
                    'mae': mae,
                    'rmse': rmse,
                    'r2_score': r2,
                    'training_samples': len(X_train)
                }
                
                self.logger.info(f"{model_name} trained - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")
            
            return ensemble_metrics
            
        except Exception as e:
            self.logger.error(f"Error training ensemble models: {str(e)}")
            raise
    
    def predict_demand(self, model_name: str, data: pd.DataFrame, 
                      forecast_hours: int = 24) -> Dict[str, Any]:
        """Generate demand predictions"""
        try:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
            
            model = self.models[model_name]
            predictions = []
            
            if model_name == 'prophet':
                # Prophet prediction
                future_data = data.reset_index()[['timestamp']].rename(columns={'timestamp': 'ds'})
                
                # Add future timestamps
                last_timestamp = future_data['ds'].iloc[-1]
                future_timestamps = pd.date_range(
                    start=last_timestamp + timedelta(hours=1),
                    periods=forecast_hours,
                    freq='H'
                )
                
                future_df = pd.DataFrame({'ds': list(future_data['ds']) + list(future_timestamps)})
                
                # Add regressors if available
                if 'temperature' in data.columns:
                    # For simplicity, use last known values for future predictions
                    last_temp = data['temperature'].iloc[-1]
                    future_df['temperature'] = list(data['temperature']) + [last_temp] * forecast_hours
                
                forecast = model.predict(future_df)
                predictions = forecast['yhat'].tolist()
                
            elif model_name == 'lstm':
                # LSTM prediction
                scaler_X = self.scalers['lstm_X']
                scaler_y = self.scalers['lstm_y']
                
                # Prepare input data
                X = data[self.feature_columns].values
                X_scaled = scaler_X.transform(X)
                
                # Use last sequence for prediction
                seq_length = self.model_configs['lstm']['sequence_length']
                last_sequence = X_scaled[-seq_length:].reshape(1, seq_length, -1)
                
                # Generate predictions
                current_sequence = last_sequence.copy()
                for _ in range(forecast_hours):
                    pred_scaled = model.predict(current_sequence, verbose=0)
                    pred = scaler_y.inverse_transform(pred_scaled)[0, 0]
                    predictions.append(pred)
                    
                    # Update sequence (simplified - in practice, you'd update with actual features)
                    current_sequence = np.roll(current_sequence, -1, axis=1)
                    current_sequence[0, -1, 0] = pred_scaled[0, 0]  # Update demand feature
                
            else:
                # Traditional ML models
                scaler = self.scalers.get('ensemble')
                
                # For simplicity, use last known feature values for future predictions
                last_features = data[self.feature_columns].iloc[-1:].values
                
                if scaler and model_name != 'random_forest':
                    last_features_scaled = scaler.transform(last_features)
                    pred = model.predict(last_features_scaled)[0]
                else:
                    pred = model.predict(last_features)[0]
                
                # Repeat prediction for all forecast hours (simplified approach)
                predictions = [pred] * forecast_hours
            
            # Generate timestamps for predictions
            last_timestamp = data.index[-1]
            forecast_timestamps = pd.date_range(
                start=last_timestamp + timedelta(hours=1),
                periods=forecast_hours,
                freq='H'
            )
            
            result = {
                'model_name': model_name,
                'predictions': predictions,
                'timestamps': [ts.isoformat() for ts in forecast_timestamps],
                'forecast_horizon_hours': forecast_hours,
                'generated_at': datetime.now().isoformat()
            }
            
            self.logger.info(f"Generated {forecast_hours}h forecast using {model_name}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating predictions: {str(e)}")
            raise
    
    def get_ensemble_prediction(self, data: pd.DataFrame, 
                              forecast_hours: int = 24) -> Dict[str, Any]:
        """Generate ensemble prediction from multiple models"""
        try:
            model_predictions = {}
            weights = {
                'prophet': 0.3,
                'lstm': 0.4,
                'random_forest': 0.2,
                'gradient_boosting': 0.1
            }
            
            # Get predictions from all available models
            for model_name in self.models.keys():
                try:
                    pred_result = self.predict_demand(model_name, data, forecast_hours)
                    model_predictions[model_name] = pred_result['predictions']
                except Exception as e:
                    self.logger.warning(f"Failed to get prediction from {model_name}: {str(e)}")
                    continue
            
            if not model_predictions:
                raise ValueError("No models available for ensemble prediction")
            
            # Calculate weighted ensemble
            ensemble_predictions = []
            for i in range(forecast_hours):
                weighted_sum = 0
                total_weight = 0
                
                for model_name, predictions in model_predictions.items():
                    if i < len(predictions):
                        weight = weights.get(model_name, 0.25)
                        weighted_sum += predictions[i] * weight
                        total_weight += weight
                
                if total_weight > 0:
                    ensemble_predictions.append(weighted_sum / total_weight)
                else:
                    ensemble_predictions.append(0)
            
            # Generate timestamps
            last_timestamp = data.index[-1]
            forecast_timestamps = pd.date_range(
                start=last_timestamp + timedelta(hours=1),
                periods=forecast_hours,
                freq='H'
            )
            
            result = {
                'model_name': 'ensemble',
                'predictions': ensemble_predictions,
                'timestamps': [ts.isoformat() for ts in forecast_timestamps],
                'individual_predictions': model_predictions,
                'weights': weights,
                'forecast_horizon_hours': forecast_hours,
                'generated_at': datetime.now().isoformat()
            }
            
            self.logger.info(f"Generated ensemble forecast for {forecast_hours} hours")
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating ensemble prediction: {str(e)}")
            raise
    
    def save_models(self, filepath: str) -> None:
        """Save trained models to disk"""
        try:
            model_data = {
                'models': {},
                'scalers': self.scalers,
                'feature_columns': self.feature_columns,
                'model_configs': self.model_configs
            }
            
            # Save non-TensorFlow models
            for name, model in self.models.items():
                if name != 'lstm':
                    model_data['models'][name] = model
            
            # Save to pickle
            joblib.dump(model_data, f"{filepath}_models.pkl")
            
            # Save LSTM model separately
            if 'lstm' in self.models:
                self.models['lstm'].save(f"{filepath}_lstm_model.h5")
            
            self.logger.info(f"Models saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving models: {str(e)}")
            raise
    
    def load_models(self, filepath: str) -> None:
        """Load trained models from disk"""
        try:
            # Load main model data
            model_data = joblib.load(f"{filepath}_models.pkl")
            
            self.models = model_data['models']
            self.scalers = model_data['scalers']
            self.feature_columns = model_data['feature_columns']
            self.model_configs = model_data['model_configs']
            
            # Load LSTM model if exists
            try:
                self.models['lstm'] = tf.keras.models.load_model(f"{filepath}_lstm_model.h5")
            except:
                self.logger.warning("LSTM model not found or failed to load")
            
            self.logger.info(f"Models loaded from {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error loading models: {str(e)}")
            raise
    
    # Helper methods
    def _create_sequences(self, X: np.ndarray, y: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        X_seq, y_seq = [], []
        
        for i in range(seq_length, len(X)):
            X_seq.append(X[i-seq_length:i])
            y_seq.append(y[i])
        
        return np.array(X_seq), np.array(y_seq)
    
    def _calculate_heat_index(self, temperature: pd.Series, humidity: pd.Series) -> pd.Series:
        """Calculate heat index from temperature and humidity"""
        # Simplified heat index calculation
        return temperature + 0.5 * (humidity - 50) / 100 * (temperature - 20)
    
    def _get_holiday_indicator(self, timestamps: pd.DatetimeIndex) -> pd.Series:
        """Get holiday indicators (simplified)"""
        # This is a simplified version - in practice, you'd use a proper holiday library
        holidays = pd.Series(0, index=timestamps)
        
        # Mark some common holidays (simplified)
        for ts in timestamps:
            if (ts.month == 1 and ts.day == 1) or \
               (ts.month == 12 and ts.day == 25) or \
               (ts.month == 7 and ts.day == 4):
                holidays[ts] = 1
        
        return holidays