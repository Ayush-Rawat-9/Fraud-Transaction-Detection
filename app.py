from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
feature_names = None

def load_model():
    """Load the trained model and scaler"""
    global model, scaler, feature_names
    
    try:
        # Check if model file exists, if not train a new one
        if not os.path.exists('fraud_detection_model.pkl'):
            print("Training new model...")
            train_and_save_model()
        
        # Load the model
        with open('fraud_detection_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
            model = model_data['model']
            scaler = model_data['scaler']
            feature_names = model_data['feature_names']
        
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def train_and_save_model():
    """Train a new model and save it"""
    global model, scaler, feature_names
    
    try:
        # Load dataset
        df = pd.read_csv('AIML Dataset.csv')
        
        # Drop high-cardinality columns
        df = df.drop(columns=['nameOrig', 'nameDest'])
        
        # Preprocess data
        categorical_cols = df.select_dtypes(include=['object']).columns
        if not categorical_cols.empty:
            df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        else:
            df_encoded = df.copy()
        
        # Separate features and target
        X = df_encoded.drop('isFraud', axis=1)
        y = df_encoded['isFraud']
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        
        # Handle imbalanced data
        from imblearn.under_sampling import RandomUnderSampler
        rus = RandomUnderSampler(random_state=42, sampling_strategy='majority')
        X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
        
        # Train model
        rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_classifier.fit(X_resampled, y_resampled)
        
        # Save model
        model_data = {
            'model': rf_classifier,
            'scaler': None,  # No scaling needed for Random Forest
            'feature_names': X.columns.tolist()
        }
        
        with open('fraud_detection_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        model = rf_classifier
        scaler = None
        feature_names = X.columns.tolist()
        
        print("Model trained and saved successfully!")
        return True
        
    except Exception as e:
        print(f"Error training model: {e}")
        return False

def preprocess_input(data):
    """Preprocess input data to match model features saved at train time."""
    global feature_names
    try:
        # Normalize keys (ensure correct casing for 'type')
        payload = dict(data)
        if 'type' in payload and isinstance(payload['type'], str):
            payload['type'] = payload['type'].upper()
        
        # Create DataFrame
        input_df = pd.DataFrame([payload])
        
        # One-hot encode categorical columns consistent with training
        if 'type' in input_df.columns:
            input_df = pd.get_dummies(input_df, columns=['type'], drop_first=True)
        
        # If model feature_names are known, align strictly to them
        if feature_names is not None:
            # Add any missing columns with 0
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            # Keep only the columns the model was trained with and in the same order
            input_df = input_df.reindex(columns=feature_names, fill_value=0)
        
        # Ensure numeric types where applicable
        numeric_cols = [c for c in input_df.columns if c != 'isFraud']
        input_df[numeric_cols] = input_df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        
        return input_df
    except Exception as e:
        print(f"Error preprocessing input: {e}")
        return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for fraud prediction"""
    try:
        # Get input data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                         'oldbalanceDest', 'newbalanceDest', 'isFlaggedFraud']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Preprocess input
        processed_data = preprocess_input(data)
        if processed_data is None:
            return jsonify({'error': 'Error preprocessing input data'}), 500
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        # Format response
        result = {
            'prediction': int(prediction),
            'fraud_probability': float(prediction_proba[1]),
            'legitimate_probability': float(prediction_proba[0]),
            'is_fraud': bool(prediction),
            'message': 'FRAUD DETECTED!' if prediction == 1 else 'Transaction appears legitimate'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Exiting...")
