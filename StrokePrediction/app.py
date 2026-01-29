import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, render_template, jsonify

# --- Configuration ---
app = Flask(__name__)

# --- Load the Model Pipeline ---
# This model includes the preprocessors, SMOTE logic, and the final LDA model.
try:
    with open('pipeline.pkl', 'rb') as file:
        model_pipeline = pickle.load(file)
    print("Model pipeline loaded successfully.")
except FileNotFoundError:
    print("ERROR: pipeline.pkl not found. Please run model_training.py first.")
    model_pipeline = None

# --- Define Expected Columns ---
# These must match the features used in model_training.py, in the correct order.
# 'gender' will be handled separately as it was identified in the notebook.
INPUT_COLUMNS = [
    'gender', 'age', 'hypertension', 'heart_disease', 'ever_married',
    'work_type', 'Residence_type', 'avg_glucose_level', 'bmi',
    'smoking_status'
]

# --- Flask Routes ---

@app.route('/')
def home():
    """Renders the input form for stroke prediction."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the prediction request."""
    if model_pipeline is None:
        return jsonify({'error': 'Model not loaded. Check server logs.'})

    try:
        # Get data from the form
        data = request.form.to_dict()
        
        # --- Data Validation and Formatting ---
        # 1. Convert numerical fields to float 
        # 2. Extract input values based on expected column order
        
        input_data = {}
        input_data['gender'] = data.get('gender')
        
        try:
            # Handle numerical inputs
            input_data['age'] = int(data.get('age'))
            input_data['avg_glucose_level'] = int(data.get('avg_glucose_level'))
            
            # Handle BMI, which may be missing in the original data (imputer handles NaN)
            bmi_val = data.get('bmi')
            input_data['bmi'] = float(bmi_val) if bmi_val else np.nan

            # Handle binary/categorical inputs
            input_data['hypertension'] = int(data.get('hypertension'))
            input_data['heart_disease'] = int(data.get('heart_disease'))
            input_data['ever_married'] = data.get('ever_married')
            input_data['work_type'] = data.get('work_type')
            input_data['Residence_type'] = data.get('Residence_type')
            input_data['smoking_status'] = data.get('smoking_status')

        except ValueError:
            return jsonify({'error': 'Invalid numerical input for age, glucose, or BMI.'})

        
        # Create DataFrame in the exact order the model expects
        df_predict = pd.DataFrame([input_data])[INPUT_COLUMNS]

        # Use predict_proba to get the probability of stroke (class 1)
        probabilities = model_pipeline.predict_proba(df_predict)
        stroke_prob = probabilities[0][1] * 100 # Probability of class 1 (stroke)

        # Generate a clear response
        prediction_result = {
            'probability': f"{stroke_prob:.2f}%",
            'outcome': 'High Risk (Seek Medical Advice)' if stroke_prob > 50 else 'Low Risk',
            'model_type': 'Linear Discriminant Analysis (LDA) with SMOTE',
            'input_features': df_predict.iloc[0].to_dict()
        }

        return render_template('index.html', prediction=prediction_result)

    except Exception as e:
        app.logger.error(f"Prediction error: {e}")
        return jsonify({'error': f'An unexpected error occurred: {e}'})

# --- Run the Flask Application ---
if __name__ == '__main__':
    # Add a logger for debugging
    import logging
    logging.basicConfig(level=logging.INFO)
    app.run(debug=True)