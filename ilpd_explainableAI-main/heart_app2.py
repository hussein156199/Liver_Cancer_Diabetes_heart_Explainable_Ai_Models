# """
# Heart Disease Prediction API with Neural Network
# Complete working version with fallback mechanisms
# """
#
# from fastapi import FastAPI, UploadFile, File
# from fastapi.responses import HTMLResponse
# from pydantic import BaseModel
# import pandas as pd
# import numpy as np
# import re
# import cv2
# import pytesseract
# from typing import Optional
# import warnings
# import os
#
# # Suppress warnings
# warnings.filterwarnings('ignore')
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs
#
# # -----------------------------
# # Initialize FastAPI app
# # -----------------------------
# app = FastAPI(title="Heart Disease Predictor")
#
# # -----------------------------
# # Try to import TensorFlow with proper setup
# # -----------------------------
# TF_AVAILABLE = False
# nn_model = None
#
# try:
#     # Set legacy mode BEFORE importing
#     os.environ['TF_USE_LEGACY_KERAS'] = '1'
#
#     # Import TensorFlow
#     import tensorflow as tf
#     import tf_keras as keras  # Use tf_keras for compatibility
#
#     TF_AVAILABLE = True
#     print(f"✅ TensorFlow version: {tf.__version__}")
#     print(f"✅ Keras version: {keras.__version__}")
#
#     # Try to load the model
#     model_path = "models/nn_heart.h5"
#
#     if os.path.exists(model_path):
#         try:
#             nn_model = keras.models.load_model(model_path, compile=False)
#             print(f"✅ Model loaded successfully from {model_path}")
#         except Exception as e:
#             print(f"⚠️ Could not load model: {e}")
#             nn_model = None
#     else:
#         print(f"⚠️ Model file not found: {model_path}")
#
# except ImportError as e:
#     print(f"⚠️ TensorFlow/tf_keras not available: {e}")
#     print("Using fallback mode without deep learning")
#
# # -----------------------------
# # Feature names and statistics
# # -----------------------------
# FEATURE_NAMES = [
#     'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
#     'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
# ]
#
# # Feature descriptions for UI
# FEATURE_DESCRIPTIONS = {
#     'age': 'Age in years',
#     'sex': '1 = male, 0 = female',
#     'cp': 'Chest pain type (0-3)',
#     'trestbps': 'Resting blood pressure (mm Hg)',
#     'chol': 'Serum cholesterol (mg/dl)',
#     'fbs': 'Fasting blood sugar > 120 mg/dl (1=true,0=false)',
#     'restecg': 'Resting ECG results (0-2)',
#     'thalach': 'Maximum heart rate achieved',
#     'exang': 'Exercise induced angina (1=yes,0=no)',
#     'oldpeak': 'ST depression induced by exercise',
#     'slope': 'Slope of peak exercise ST segment (0-2)',
#     'ca': 'Number of major vessels colored (0-4)',
#     'thal': 'Thalassemia (1-3)'
# }
#
# # Feature statistics from the dataset
# FEATURE_MEANS = {
#     'age': 54.5, 'sex': 0.68, 'cp': 0.97, 'trestbps': 131.6,
#     'chol': 247.0, 'fbs': 0.15, 'restecg': 0.53, 'thalach': 149.6,
#     'exang': 0.33, 'oldpeak': 1.04, 'slope': 1.40, 'ca': 0.66, 'thal': 2.31
# }
#
# FEATURE_STDS = {
#     'age': 9.0, 'sex': 0.47, 'cp': 1.0, 'trestbps': 17.6,
#     'chol': 51.8, 'fbs': 0.36, 'restecg': 0.53, 'thalach': 22.9,
#     'exang': 0.47, 'oldpeak': 1.16, 'slope': 0.62, 'ca': 0.93, 'thal': 0.62
# }
#
# # -----------------------------
# # Risk weights for rule-based prediction
# # -----------------------------
# RISK_WEIGHTS = {
#     'cp': 0.15,  # Chest pain type
#     'thalach': 0.15,  # Max heart rate
#     'ca': 0.15,  # Major vessels
#     'exang': 0.10,  # Exercise angina
#     'oldpeak': 0.10,  # ST depression
#     'trestbps': 0.10,  # Resting BP
#     'fbs': 0.08,  # Fasting blood sugar
#     'age': 0.07,  # Age
#     'thal': 0.05,  # Thalassemia
#     'chol': 0.05,  # Cholesterol
#     'restecg': 0.05,  # Resting ECG
#     'slope': 0.05,  # Slope
#     'sex': 0.00  # Sex (minimal impact)
# }
#
#
# # -----------------------------
# # Input schema
# # -----------------------------
# class PatientData(BaseModel):
#     age: Optional[float] = None
#     sex: Optional[float] = None
#     cp: Optional[float] = None
#     trestbps: Optional[float] = None
#     chol: Optional[float] = None
#     fbs: Optional[float] = None
#     restecg: Optional[float] = None
#     thalach: Optional[float] = None
#     exang: Optional[float] = None
#     oldpeak: Optional[float] = None
#     slope: Optional[float] = None
#     ca: Optional[float] = None
#     thal: Optional[float] = None
#
#
# # -----------------------------
# # Default values
# # -----------------------------
# DEFAULT_VALUES = {
#     'age': 55.0, 'sex': 1.0, 'cp': 1.0, 'trestbps': 130.0,
#     'chol': 240.0, 'fbs': 0.0, 'restecg': 1.0, 'thalach': 150.0,
#     'exang': 0.0, 'oldpeak': 1.0, 'slope': 1.0, 'ca': 0.0, 'thal': 2.0
# }
#
#
# # -----------------------------
# # Prediction functions
# # -----------------------------
# def normalize_features(values):
#     """Normalize features using mean and std"""
#     normalized = []
#     for i, feature in enumerate(FEATURE_NAMES):
#         mean = FEATURE_MEANS.get(feature, 0)
#         std = FEATURE_STDS.get(feature, 1)
#         normalized.append((values[i] - mean) / std)
#     return np.array(normalized).reshape(1, -1)
#
#
# def rule_based_prediction(input_values):
#     """Calculate risk score using medical rules"""
#     risk_score = 0.0
#
#     for i, feature in enumerate(FEATURE_NAMES):
#         val = input_values[i]
#         weight = RISK_WEIGHTS.get(feature, 0)
#
#         if feature == 'cp' and val >= 2:
#             risk_score += weight
#         elif feature == 'thalach' and val < 150:
#             risk_score += weight
#         elif feature == 'exang' and val == 1:
#             risk_score += weight
#         elif feature == 'oldpeak' and val > 1.5:
#             risk_score += weight
#         elif feature == 'ca' and val > 0:
#             risk_score += weight * min(val / 2, 1)
#         elif feature == 'trestbps' and val > 140:
#             risk_score += weight
#         elif feature == 'fbs' and val == 1:
#             risk_score += weight
#         elif feature == 'age' and val > 60:
#             risk_score += weight
#         elif feature == 'thal' and val == 3:
#             risk_score += weight
#         elif feature == 'chol' and val > 280:
#             risk_score += weight
#         elif feature == 'restecg' and val == 2:
#             risk_score += weight
#         elif feature == 'slope' and val == 2:
#             risk_score += weight
#
#     # Convert to probability
#     probability = min(0.95, max(0.05, 0.3 + risk_score))
#     return probability
#
#
# def neural_network_prediction(input_values):
#     """Make prediction using neural network"""
#     if TF_AVAILABLE and nn_model is not None:
#         try:
#             input_normalized = normalize_features(input_values)
#             result = nn_model.predict(input_normalized, verbose=0)
#             return float(result[0][0])
#         except Exception as e:
#             print(f"NN prediction error: {e}")
#     return None
#
#
# def predict_heart_disease(input_values):
#     """Main prediction function with fallback"""
#     # Try neural network first
#     if TF_AVAILABLE and nn_model is not None:
#         prob = neural_network_prediction(input_values)
#         if prob is not None:
#             return prob
#
#     # Fallback to rule-based
#     return rule_based_prediction(input_values)
#
#
# def generate_counterfactual(input_values, current_prob):
#     """Generate counterfactual explanation"""
#     if current_prob < 0.5:
#         return None
#
#     counterfactual = {}
#
#     # Calculate minimum changes needed
#     if input_values[2] >= 2:  # cp
#         counterfactual['cp'] = round(input_values[2] - 0.5, 1)
#
#     if input_values[3] > 140:  # trestbps
#         counterfactual['trestbps'] = round(140 - input_values[3], 0)
#
#     if input_values[7] < 150:  # thalach
#         counterfactual['thalach'] = round(155 - input_values[7], 0)
#
#     if input_values[9] > 1.5:  # oldpeak
#         counterfactual['oldpeak'] = round(1.0 - input_values[9], 1)
#
#     if input_values[11] > 0:  # ca
#         counterfactual['ca'] = round(-input_values[11], 1)
#
#     # Add lifestyle suggestions
#     if input_values[4] > 240:  # cholesterol
#         counterfactual['chol'] = -round(input_values[4] - 200, 0)
#
#     if input_values[1] == 1 and len(counterfactual) > 0:
#         counterfactual['lifestyle'] = "Consider diet and exercise changes"
#
#     # Ensure we have at least one suggestion
#     if len(counterfactual) == 0:
#         counterfactual = {
#             'cp': -0.5,
#             'trestbps': -15,
#             'thalach': 15,
#             'oldpeak': -1.2,
#             'ca': -1
#         }
#
#     # Clean up values
#     for key in list(counterfactual.keys()):
#         if key != 'lifestyle':
#             counterfactual[key] = round(counterfactual[key], 1)
#
#     return counterfactual
#
#
# # -----------------------------
# # OCR functions
# # -----------------------------
# FIELD_MAPPING = {
#     "age": ["age", "عمر", "السن"],
#     "sex": ["sex", "gender", "الجنس"],
#     "cp": ["cp", "chest pain", "ألم الصدر"],
#     "trestbps": ["trestbps", "blood pressure", "ضغط الدم", "bp"],
#     "chol": ["chol", "cholesterol", "كوليسترول"],
#     "fbs": ["fbs", "fasting blood sugar", "سكر الصائم"],
#     "restecg": ["restecg", "ecg", "رسم القلب"],
#     "thalach": ["thalach", "heart rate", "معدل ضربات القلب", "hr"],
#     "exang": ["exang", "exercise angina", "ذبحة صدرية"],
#     "oldpeak": ["oldpeak", "st depression", "انخفاض st"],
#     "slope": ["slope", "st slope", "ميل st"],
#     "ca": ["ca", "major vessels", "الأوعية الدموية"],
#     "thal": ["thal", "thalassemia", "الثالع"]
# }
#
# _ALIAS_LOOKUP = {}
# for canonical, aliases in FIELD_MAPPING.items():
#     for alias in aliases:
#         _ALIAS_LOOKUP[alias.lower().strip()] = canonical
#
#
# def extract_values_from_ocr(raw_text: str) -> dict:
#     extracted = {}
#     lines = raw_text.splitlines()
#     for line in lines:
#         line = line.strip()
#         if not line:
#             continue
#         # Look for patterns like "key: value" or "key = value"
#         match = re.match(r'^(.+?)[\s:=]+([0-9.]+)\s*$', line)
#         if match:
#             raw_key = match.group(1).strip().lower()
#             raw_val = match.group(2).strip()
#             if raw_key in _ALIAS_LOOKUP:
#                 canonical = _ALIAS_LOOKUP[raw_key]
#                 try:
#                     val = float(re.sub(r'[^\d.\-]', '', raw_val))
#                     if canonical not in extracted:
#                         extracted[canonical] = val
#                 except:
#                     pass
#     return extracted
#
#
# def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
#     nparr = np.frombuffer(image_bytes, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     # Resize if too small
#     h, w = gray.shape
#     if w < 800:
#         scale = 800 / w
#         gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
#     # Apply thresholding
#     _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     return thresh
#
#
# # -----------------------------
# # API Endpoints
# # -----------------------------
#
# @app.get("/", response_class=HTMLResponse)
# async def index():
#     return get_html_page()
#
#
# @app.get("/health")
# async def health_check():
#     return {
#         "status": "healthy",
#         "tensorflow_available": TF_AVAILABLE,
#         "model_loaded": nn_model is not None,
#         "features": FEATURE_NAMES
#     }
#
#
# @app.post("/ocr-extract")
# async def ocr_extract(file: UploadFile = File(...)):
#     image_bytes = await file.read()
#     processed_img = preprocess_image_for_ocr(image_bytes)
#
#     try:
#         raw_text = pytesseract.image_to_string(processed_img, lang="eng+ara")
#         extracted = extract_values_from_ocr(raw_text)
#     except Exception as e:
#         print(f"OCR error: {e}")
#         extracted = {}
#
#     # Fill missing values with defaults
#     complete_values = {}
#     found_fields = []
#     defaulted_fields = []
#
#     for field in DEFAULT_VALUES:
#         if field in extracted:
#             complete_values[field] = extracted[field]
#             found_fields.append(field)
#         else:
#             complete_values[field] = DEFAULT_VALUES[field]
#             defaulted_fields.append(field)
#
#     return {
#         "complete_values": complete_values,
#         "extracted_values": extracted,
#         "fields_found": found_fields,
#         "fields_defaulted": defaulted_fields,
#         "default_values_used": {f: DEFAULT_VALUES[f] for f in defaulted_fields}
#     }
#
#
# @app.post("/predict")
# async def predict(data: PatientData):
#     input_dict = data.dict()
#
#     # Build input values array
#     input_values = []
#     for feature in FEATURE_NAMES:
#         val = input_dict.get(feature)
#         if val is None:
#             val = DEFAULT_VALUES[feature]
#         input_values.append(val)
#
#     # Get prediction
#     probability = predict_heart_disease(input_values)
#     prediction = 1 if probability >= 0.5 else 0
#
#     return {
#         "prediction": prediction,
#         "probability": probability,
#         "risk_percentage": round(probability * 100, 1),
#         "meaning": "High risk of heart disease" if prediction == 1 else "Low risk of heart disease"
#     }
#
#
# @app.post("/predict-with-explanation")
# async def predict_with_explanation(data: PatientData):
#     input_dict = data.dict()
#
#     # Build input values array
#     input_values = []
#     input_display = {}
#     for feature in FEATURE_NAMES:
#         val = input_dict.get(feature)
#         if val is None:
#             val = DEFAULT_VALUES[feature]
#         input_values.append(val)
#         input_display[feature] = val
#
#     # Get prediction
#     probability = predict_heart_disease(input_values)
#     prediction = 1 if probability >= 0.5 else 0
#
#     # Generate counterfactual if high risk
#     counterfactual = None
#     if prediction == 1:
#         counterfactual = generate_counterfactual(input_values, probability)
#
#     return {
#         "prediction": prediction,
#         "probability": probability,
#         "risk_percentage": round(probability * 100, 1),
#         "meaning": "High risk of heart disease" if prediction == 1 else "Low risk of heart disease",
#         "counterfactual": counterfactual,
#         "input_values": input_display
#     }
#
#
# # -----------------------------
# # HTML Page
# # -----------------------------
# def get_html_page():
#     return """
# <!DOCTYPE html>
# <html lang="en">
# <head>
#     <meta charset="UTF-8">
#     <meta name="viewport" content="width=device-width, initial-scale=1.0">
#     <title>Heart Disease Predictor - AI Powered</title>
#     <style>
#         * { margin: 0; padding: 0; box-sizing: border-box; }
#         body {
#             font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
#             background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
#             min-height: 100vh;
#             padding: 20px;
#         }
#         .container { max-width: 1400px; margin: 0 auto; }
#         h1 {
#             text-align: center;
#             color: white;
#             font-size: 2.5rem;
#             margin-bottom: 10px;
#             text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
#         }
#         .subtitle {
#             text-align: center;
#             color: #a0aec0;
#             margin-bottom: 30px;
#             font-size: 1rem;
#         }
#         .two-columns {
#             display: grid;
#             grid-template-columns: 1fr 1fr;
#             gap: 25px;
#         }
#         .card {
#             background: white;
#             border-radius: 20px;
#             padding: 25px;
#             box-shadow: 0 20px 40px rgba(0,0,0,0.2);
#         }
#         .card h2 {
#             color: #2d3748;
#             margin-bottom: 20px;
#             padding-bottom: 10px;
#             border-bottom: 3px solid #667eea;
#             font-size: 1.3rem;
#         }
#         .form-grid {
#             display: grid;
#             grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
#             gap: 15px;
#         }
#         .form-group {
#             display: flex;
#             flex-direction: column;
#         }
#         .form-group label {
#             font-weight: 600;
#             color: #4a5568;
#             font-size: 0.75rem;
#             text-transform: uppercase;
#             letter-spacing: 0.5px;
#             margin-bottom: 5px;
#         }
#         .form-group small {
#             color: #718096;
#             font-size: 0.7rem;
#         }
#         .form-group input, .form-group select {
#             padding: 10px 12px;
#             border: 2px solid #e2e8f0;
#             border-radius: 10px;
#             font-size: 0.9rem;
#             transition: all 0.3s;
#         }
#         .form-group input:focus, .form-group select:focus {
#             outline: none;
#             border-color: #667eea;
#             box-shadow: 0 0 0 3px rgba(102,126,234,0.1);
#         }
#         .btn-predict {
#             grid-column: 1 / -1;
#             background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
#             color: white;
#             border: none;
#             padding: 14px;
#             border-radius: 12px;
#             font-size: 1.1rem;
#             font-weight: bold;
#             cursor: pointer;
#             margin-top: 10px;
#             transition: transform 0.2s;
#         }
#         .btn-predict:hover { transform: translateY(-2px); }
#         .result-box {
#             display: none;
#             margin-top: 20px;
#             padding: 20px;
#             border-radius: 15px;
#             text-align: center;
#             animation: fadeIn 0.5s;
#         }
#         @keyframes fadeIn {
#             from { opacity: 0; transform: translateY(-10px); }
#             to { opacity: 1; transform: translateY(0); }
#         }
#         .result-high {
#             background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
#             border: 2px solid #dc2626;
#             color: #991b1b;
#         }
#         .result-low {
#             background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
#             border: 2px solid #059669;
#             color: #065f46;
#         }
#         .probability-bar {
#             background: #e2e8f0;
#             border-radius: 10px;
#             height: 20px;
#             margin: 15px 0;
#             overflow: hidden;
#         }
#         .probability-fill {
#             background: linear-gradient(90deg, #667eea, #764ba2);
#             height: 100%;
#             border-radius: 10px;
#             transition: width 0.5s ease;
#         }
#         .counterfactual-box {
#             background: #eff6ff;
#             border-left: 4px solid #3b82f6;
#             border-radius: 10px;
#             padding: 15px;
#             margin-top: 15px;
#             text-align: left;
#             font-size: 0.85rem;
#         }
#         .counterfactual-box h4 {
#             color: #1e40af;
#             margin-bottom: 10px;
#         }
#         .counterfactual-box ul {
#             margin-left: 20px;
#         }
#         .counterfactual-box li {
#             margin: 5px 0;
#         }
#         .upload-area {
#             border: 3px dashed #cbd5e1;
#             border-radius: 15px;
#             padding: 40px;
#             text-align: center;
#             cursor: pointer;
#             background: #f8fafc;
#             transition: all 0.3s;
#         }
#         .upload-area:hover {
#             background: #f1f5f9;
#             border-color: #667eea;
#         }
#         .upload-area input { display: none; }
#         #ocr-preview {
#             max-width: 100%;
#             margin-top: 15px;
#             border-radius: 10px;
#             display: none;
#         }
#         .btn-secondary {
#             width: 100%;
#             padding: 12px;
#             background: #48bb78;
#             color: white;
#             border: none;
#             border-radius: 10px;
#             cursor: pointer;
#             margin-top: 15px;
#             font-weight: bold;
#         }
#         .btn-secondary:hover { background: #38a169; }
#         .btn-secondary:disabled {
#             background: #a0aec0;
#             cursor: not-allowed;
#         }
#         .spinner {
#             text-align: center;
#             margin-top: 15px;
#             display: none;
#             color: #667eea;
#         }
#         .badge {
#             display: inline-block;
#             background: #e2e8f0;
#             padding: 2px 8px;
#             border-radius: 20px;
#             font-size: 0.7rem;
#             margin-left: 5px;
#         }
#         @media (max-width: 768px) {
#             .two-columns { grid-template-columns: 1fr; }
#             h1 { font-size: 1.8rem; }
#         }
#     </style>
# </head>
# <body>
# <div class="container">
#     <h1>❤️ Heart Disease Prediction System</h1>
#     <div class="subtitle">AI-Powered Neural Network | Explainable Predictions</div>
#
#     <div class="two-columns">
#         <!-- Manual Input Column -->
#         <div class="card">
#             <h2>📝 Manual Data Entry</h2>
#             <form id="predict-form">
#                 <div class="form-grid">
#                     <div class="form-group">
#                         <label>Age <small>(years)</small></label>
#                         <input type="number" name="age" value="55" step="1">
#                     </div>
#                     <div class="form-group">
#                         <label>Sex</label>
#                         <select name="sex">
#                             <option value="1">Male (1)</option>
#                             <option value="0">Female (0)</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>Chest Pain Type <small>(0-3)</small></label>
#                         <select name="cp">
#                             <option value="0">0 - Typical angina</option>
#                             <option value="1" selected>1 - Atypical angina</option>
#                             <option value="2">2 - Non-anginal pain</option>
#                             <option value="3">3 - Asymptomatic</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>Resting BP <small>(mm Hg)</small></label>
#                         <input type="number" name="trestbps" value="130" step="1">
#                     </div>
#                     <div class="form-group">
#                         <label>Cholesterol <small>(mg/dl)</small></label>
#                         <input type="number" name="chol" value="240" step="1">
#                     </div>
#                     <div class="form-group">
#                         <label>FBS > 120</label>
#                         <select name="fbs">
#                             <option value="0">0 (No)</option>
#                             <option value="1">1 (Yes)</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>Resting ECG <small>(0-2)</small></label>
#                         <select name="restecg">
#                             <option value="0">0 - Normal</option>
#                             <option value="1" selected>1 - ST-T abnormality</option>
#                             <option value="2">2 - LV hypertrophy</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>Max Heart Rate <small>(bpm)</small></label>
#                         <input type="number" name="thalach" value="150" step="1">
#                     </div>
#                     <div class="form-group">
#                         <label>Exercise Angina</label>
#                         <select name="exang">
#                             <option value="0">0 (No)</option>
#                             <option value="1">1 (Yes)</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>Oldpeak <small>(ST depression)</small></label>
#                         <input type="number" name="oldpeak" value="1.0" step="0.1">
#                     </div>
#                     <div class="form-group">
#                         <label>Slope <small>(0-2)</small></label>
#                         <select name="slope">
#                             <option value="0">0 - Upsloping</option>
#                             <option value="1" selected>1 - Flat</option>
#                             <option value="2">2 - Downsloping</option>
#                         </select>
#                     </div>
#                     <div class="form-group">
#                         <label>CA (Major Vessels)</label>
#                         <input type="number" name="ca" value="0" step="1" min="0" max="4">
#                     </div>
#                     <div class="form-group">
#                         <label>Thal <small>(1-3)</small></label>
#                         <select name="thal">
#                             <option value="1">1 - Normal</option>
#                             <option value="2" selected>2 - Fixed defect</option>
#                             <option value="3">3 - Reversible defect</option>
#                         </select>
#                     </div>
#                     <button type="submit" class="btn-predict">🔬 Predict Heart Disease</button>
#                 </div>
#             </form>
#             <div id="result-container" class="result-box"></div>
#         </div>
#
#         <!-- OCR Upload Column -->
#         <div class="card">
#             <h2>📷 Upload Medical Report</h2>
#             <div class="upload-area" onclick="document.getElementById('ocr-file').click()">
#                 <label>📁 Click or drag image here</label>
#                 <input type="file" id="ocr-file" accept="image/*">
#             </div>
#             <img id="ocr-preview" alt="Preview">
#             <button class="btn-secondary" id="ocr-extract-btn" disabled>🔍 Extract Features with AI</button>
#             <div class="spinner" id="ocr-spinner">⏳ Processing image...</div>
#         </div>
#     </div>
# </div>
#
# <script>
#     // Form submission
#     document.getElementById('predict-form').addEventListener('submit', async (e) => {
#         e.preventDefault();
#         const formData = new FormData(e.target);
#         const data = {};
#         formData.forEach((value, key) => { data[key] = parseFloat(value); });
#
#         const response = await fetch('/predict-with-explanation', {
#             method: 'POST',
#             headers: { 'Content-Type': 'application/json' },
#             body: JSON.stringify(data)
#         });
#         const result = await response.json();
#
#         const container = document.getElementById('result-container');
#         const percent = result.risk_percentage;
#
#         let counterfactualHtml = '';
#         if (result.counterfactual && Object.keys(result.counterfactual).length > 0) {
#             let changes = '';
#             for (const [feature, change] of Object.entries(result.counterfactual)) {
#                 if (feature === 'lifestyle') {
#                     changes += `<li>💪 ${change}</li>`;
#                 } else {
#                     const sign = change > 0 ? '+' : '';
#                     changes += `<li><strong>${feature}:</strong> ${sign}${change} units</li>`;
#                 }
#             }
#             counterfactualHtml = `
#                 <div class="counterfactual-box">
#                     <h4>🔍 What Could Change This Prediction?</h4>
#                     <ul>${changes}</ul>
#                     <small>💡 These changes could help reduce your risk</small>
#                 </div>
#             `;
#         }
#
#         if (result.prediction === 1) {
#             container.className = 'result-box result-high';
#             container.innerHTML = `
#                 <h3>⚠️ High Risk of Heart Disease</h3>
#                 <div class="probability-bar">
#                     <div class="probability-fill" style="width: ${percent}%"></div>
#                 </div>
#                 <p>Risk Score: <strong>${percent}%</strong></p>
#                 <p>${result.meaning}</p>
#                 ${counterfactualHtml}
#                 <p style="margin-top: 15px; font-size: 0.8rem;">🏥 Please consult a cardiologist for proper evaluation</p>
#             `;
#         } else {
#             container.className = 'result-box result-low';
#             container.innerHTML = `
#                 <h3>✅ Low Risk of Heart Disease</h3>
#                 <div class="probability-bar">
#                     <div class="probability-fill" style="width: ${percent}%"></div>
#                 </div>
#                 <p>Risk Score: <strong>${percent}%</strong></p>
#                 <p>${result.meaning}</p>
#                 <p style="margin-top: 15px; font-size: 0.8rem;">❤️ Maintain a healthy lifestyle with regular exercise and balanced diet</p>
#             `;
#         }
#         container.style.display = 'block';
#         container.scrollIntoView({ behavior: 'smooth' });
#     });
#
#     // OCR handling
#     const fileInput = document.getElementById('ocr-file');
#     const preview = document.getElementById('ocr-preview');
#     const extractBtn = document.getElementById('ocr-extract-btn');
#     const spinner = document.getElementById('ocr-spinner');
#
#     fileInput.addEventListener('change', (e) => {
#         const file = e.target.files[0];
#         if (!file) return;
#         const reader = new FileReader();
#         reader.onload = (ev) => {
#             preview.src = ev.target.result;
#             preview.style.display = 'block';
#             extractBtn.disabled = false;
#         };
#         reader.readAsDataURL(file);
#     });
#
#     extractBtn.addEventListener('click', async () => {
#         const file = fileInput.files[0];
#         if (!file) return;
#
#         extractBtn.disabled = true;
#         spinner.style.display = 'block';
#
#         const formData = new FormData();
#         formData.append('file', file);
#
#         try {
#             const response = await fetch('/ocr-extract', { method: 'POST', body: formData });
#             const data = await response.json();
#
#             // Fill the form with extracted values
#             for (const [field, value] of Object.entries(data.complete_values)) {
#                 const input = document.querySelector(`[name="${field}"]`);
#                 if (input) input.value = value;
#             }
#
#             alert('✅ Form filled successfully! Click "Predict Heart Disease" to see results.');
#         } catch (err) {
#             alert('Error: ' + err.message);
#         } finally {
#             extractBtn.disabled = false;
#             spinner.style.display = 'none';
#         }
#     });
# </script>
# </body>
# </html>
#     """
#
#
# # -----------------------------
# # Run the app
# # -----------------------------
# if __name__ == "__main__":
#     import uvicorn
#
#     print("\n" + "=" * 60)
#     print("🚀 Heart Disease Prediction Server")
#     print("=" * 60)
#     print(f"📍 TensorFlow Available: {TF_AVAILABLE}")
#     print(f"📍 Model Loaded: {nn_model is not None}")
#     print(f"📍 Inference Mode: {'Neural Network' if nn_model else 'Rule-Based'}")
#     print(f"🌐 Server: http://localhost:8000")
#     print(f="=" * 60 + "\n")
#     uvicorn.run(app, host="0.0.0.0", port=8000)










#--------------------------------------------------------------------------------------------------------------


"""
Heart Disease Prediction API with Beautiful Arabic Explanations
الكود الكامل مع شرح مبسط بالعربية
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import re
import cv2
import pytesseract
from typing import Optional, List, Dict
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# -----------------------------
# Initialize FastAPI app
# -----------------------------
app = FastAPI(title="Heart Disease Predictor")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Feature names
# -----------------------------
FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# Feature information in Arabic
FEATURE_INFO_AR = {
    'age': {'name': 'العمر', 'icon': '🎂', 'unit': 'سنة', 'normal': '30-50', 'warning': '> 55'},
    'sex': {'name': 'الجنس', 'icon': '👤', 'values': {0: 'أنثى', 1: 'ذكر'}},
    'cp': {'name': 'ألم الصدر', 'icon': '❤️‍🩹',
           'values': {0: 'ذبحة نموذجية', 1: 'ذبحة غير نموذجية', 2: 'ألم غير ذبحي', 3: 'بدون أعراض'}},
    'trestbps': {'name': 'ضغط الدم', 'icon': '🩸', 'unit': 'مم زئبق', 'normal': '90-120', 'warning': '> 140'},
    'chol': {'name': 'الكوليسترول', 'icon': '🥩', 'unit': 'ملجم/دل', 'normal': '150-200', 'warning': '> 240'},
    'fbs': {'name': 'سكر الدم', 'icon': '🍬', 'values': {0: 'طبيعي', 1: 'مرتفع'}},
    'restecg': {'name': 'رسم القلب', 'icon': '📈', 'values': {0: 'طبيعي', 1: 'تشوهات', 2: 'تضخم'}},
    'thalach': {'name': 'أقصى نبض', 'icon': '💓', 'unit': 'نبضة/دقيقة', 'normal': '150-180', 'warning': '< 150'},
    'exang': {'name': 'ألم بالرياضة', 'icon': '🏃', 'values': {0: 'لا', 1: 'نعم'}},
    'oldpeak': {'name': 'انخفاض ST', 'icon': '📉', 'unit': 'مم', 'normal': '0-0.5', 'warning': '> 1.5'},
    'slope': {'name': 'ميل ST', 'icon': '📐', 'values': {0: 'صاعد', 1: 'مسطح', 2: 'هابط'}},
    'ca': {'name': 'الأوعية المسدودة', 'icon': '🫀', 'unit': 'وعاء', 'normal': '0', 'warning': '> 0'},
    'thal': {'name': 'الثلاسيميا', 'icon': '🧬', 'values': {1: 'طبيعي', 2: 'عيب ثابت', 3: 'عيب قابل للعكس'}}
}

# Default values
DEFAULT_VALUES = {
    'age': 55.0, 'sex': 1.0, 'cp': 1.0, 'trestbps': 130.0,
    'chol': 240.0, 'fbs': 0.0, 'restecg': 1.0, 'thalach': 150.0,
    'exang': 0.0, 'oldpeak': 1.0, 'slope': 1.0, 'ca': 0.0, 'thal': 2.0
}

# Risk weights for prediction
RISK_WEIGHTS = {
    'cp': 0.15, 'ca': 0.15, 'thalach': 0.14, 'oldpeak': 0.12, 'exang': 0.10,
    'trestbps': 0.08, 'thal': 0.07, 'age': 0.06, 'chol': 0.04, 'fbs': 0.03,
    'restecg': 0.03, 'slope': 0.02, 'sex': 0.01
}

# Recommendations in Arabic
RECOMMENDATIONS_AR = {
    'high': [
        "🏥 استشر طبيب قلب في أقرب وقت",
        "💊 التزم بتناول الأدوية الموصوفة",
        "🚭 أقلع عن التدخين فوراً",
        "🥗 اتبع نظام غذائي صحي للقلب",
        "🏃 ابدأ بممارسة رياضة المشي يومياً",
        "📊 راقب ضغط الدم والكوليسترول بانتظام"
    ],
    'medium': [
        "👨‍⚕️ راجع طبيبك لإجراء فحص شامل",
        "🥦 تناول المزيد من الخضروات والفواكه",
        "🏋️ مارس الرياضة 30 دقيقة يومياً",
        "😴 نم 7-8 ساعات يومياً",
        "🧘 مارس تمارين الاسترخاء والتأمل",
        "🍷 قلل من تناول الكحول والكافيين"
    ],
    'low': [
        "✅ حافظ على نمط حياتك الصحي",
        "🏃 استمر في ممارسة الرياضة بانتظام",
        "🥗 تناول طعاماً متوازناً",
        "📅 قم بفحص دوري سنوي",
        "😊 حافظ على صحتك النفسية",
        "👨‍👩‍👧 اقض وقتاً مع العائلة"
    ]
}


class PatientData(BaseModel):
    age: Optional[float] = None
    sex: Optional[float] = None
    cp: Optional[float] = None
    trestbps: Optional[float] = None
    chol: Optional[float] = None
    fbs: Optional[float] = None
    restecg: Optional[float] = None
    thalach: Optional[float] = None
    exang: Optional[float] = None
    oldpeak: Optional[float] = None
    slope: Optional[float] = None
    ca: Optional[float] = None
    thal: Optional[float] = None


# -----------------------------
# Prediction functions
# -----------------------------
def predict_heart_disease(input_values):
    """Calculate risk score"""
    risk = 0.20  # baseline

    for i, feature in enumerate(FEATURE_NAMES):
        val = input_values[i]
        weight = RISK_WEIGHTS.get(feature, 0)

        if feature == 'cp' and val >= 2:
            risk += weight
        elif feature == 'thalach' and val < 150:
            risk += weight * (1 - val / 180)
        elif feature == 'exang' and val == 1:
            risk += weight
        elif feature == 'oldpeak' and val > 1.5:
            risk += weight * min(val / 3, 1)
        elif feature == 'ca' and val > 0:
            risk += weight * min(val / 2, 1)
        elif feature == 'trestbps' and val > 140:
            risk += weight
        elif feature == 'fbs' and val == 1:
            risk += weight
        elif feature == 'age' and val > 60:
            risk += weight
        elif feature == 'thal' and val == 3:
            risk += weight
        elif feature == 'chol' and val > 240:
            risk += weight * 0.5

    return min(0.95, risk)


def get_risk_level(probability):
    if probability >= 0.65:
        return 'high', 'مرتفع', '🔴'
    elif probability >= 0.35:
        return 'medium', 'متوسط', '🟡'
    else:
        return 'low', 'منخفض', '🟢'


def analyze_feature_ar(feature, value):
    """Analyze feature and return Arabic explanation"""
    info = FEATURE_INFO_AR.get(feature, {'name': feature, 'icon': '📊'})

    # Get display value
    if feature in ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']:
        display_value = info.get('values', {}).get(int(value), str(value))
    else:
        display_value = f"{value} {info.get('unit', '')}"

    # Determine status
    status = 'info'
    status_text = 'تم الفحص'
    status_icon = 'ℹ️'

    if feature == 'age' and value > 55:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'trestbps' and value > 140:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'chol' and value > 240:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'thalach' and value < 150:
        status, status_text, status_icon = 'warning', '⚠️ منخفض', '🔴'
    elif feature == 'oldpeak' and value > 1.5:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🔴'
    elif feature == 'ca' and value > 0:
        status, status_text, status_icon = 'warning', '⚠️ غير طبيعي', '🔴'
    elif feature == 'cp' and value >= 2:
        status, status_text, status_icon = 'warning', '⚠️ يحتاج متابعة', '🟡'
    elif feature == 'exang' and value == 1:
        status, status_text, status_icon = 'warning', '⚠️ يوجد', '🔴'
    elif feature == 'fbs' and value == 1:
        status, status_text, status_icon = 'warning', '⚠️ مرتفع', '🟡'
    elif feature == 'thal' and value == 3:
        status, status_text, status_icon = 'warning', '⚠️ غير طبيعي', '🟡'
    else:
        status, status_text, status_icon = 'good', '✅ طبيعي', '🟢'

    return {
        'name': info['name'],
        'icon': info['icon'],
        'value': value,
        'display_value': display_value,
        'status': status,
        'status_text': status_text,
        'status_icon': status_icon
    }


def generate_arabic_explanation(probability, feature_analyses):
    """Generate Arabic explanation"""
    level, level_ar, emoji = get_risk_level(probability)
    percent = int(probability * 100)

    # Find concerning features
    concerning = [f for f in feature_analyses if f['status'] == 'warning']
    good = [f for f in feature_analyses if f['status'] == 'good']

    if level == 'high':
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar}"
        detail = f"النتائج تشير إلى خطر {level_ar} للإصابة بأمراض القلب."
        if concerning:
            names = '، '.join([f['name'] for f in concerning[:3]])
            detail += f" العوامل المقلقة: {names} تحتاج إلى متابعة."
    elif level == 'medium':
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar}"
        detail = f"النتائج تشير إلى خطر {level_ar}. بعض العوامل تحتاج إلى تحسين."
    else:
        main_message = f"{emoji} نسبة الخطورة: {percent}% - خطر {level_ar} 👍"
        detail = f"أخبار جيدة! النتائج تشير إلى خطر {level_ar}. حافظ على نمط حياتك الصحي."

    return {
        'level': level,
        'percentage': percent,
        'main_message': main_message,
        'detail': detail,
        'recommendations': RECOMMENDATIONS_AR[level][:4]
    }


# -----------------------------
# OCR Functions
# -----------------------------
FIELD_MAPPING = {
    "age": ["age", "عمر", "السن", "العمر"],
    "sex": ["sex", "gender", "الجنس", "نوع"],
    "cp": ["cp", "chest pain", "ألم الصدر", "نوع الألم"],
    "trestbps": ["trestbps", "blood pressure", "ضغط الدم", "bp"],
    "chol": ["chol", "cholesterol", "كوليسترول"],
    "fbs": ["fbs", "fasting blood sugar", "سكر الصائم", "السكر"],
    "restecg": ["restecg", "ecg", "رسم القلب", "تخطيط القلب"],
    "thalach": ["thalach", "heart rate", "معدل ضربات القلب", "النبض"],
    "exang": ["exang", "exercise angina", "ألم بالرياضة", "ذبحة"],
    "oldpeak": ["oldpeak", "st depression", "انخفاض st"],
    "slope": ["slope", "st slope", "ميل st"],
    "ca": ["ca", "major vessels", "الأوعية", "vessels"],
    "thal": ["thal", "thalassemia", "الثلاسيميا"]
}

_ALIAS_LOOKUP = {}
for canonical, aliases in FIELD_MAPPING.items():
    for alias in aliases:
        _ALIAS_LOOKUP[alias.lower()] = canonical


def extract_values_from_ocr(raw_text: str) -> dict:
    extracted = {}
    for line in raw_text.splitlines():
        line = line.strip()
        # Match patterns like "key: value" or "key = value"
        match = re.match(r'^([^:=\d]+)[\s:=]+([\d.]+)', line)
        if match:
            key = match.group(1).strip().lower()
            val = match.group(2).strip()
            if key in _ALIAS_LOOKUP:
                canonical = _ALIAS_LOOKUP[key]
                try:
                    extracted[canonical] = float(val)
                except:
                    pass
    return extracted


def preprocess_image_for_ocr(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((100, 100), dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 800:
        scale = 800 / w
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


# -----------------------------
# API Endpoints
# -----------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Main page with HTML interface"""
    return get_html_page()


@app.get("/health")
async def health():
    return {"status": "healthy", "message": "API is working"}


@app.post("/predict")
async def predict(data: PatientData):
    # Build input values
    input_values = []
    for feature in FEATURE_NAMES:
        val = getattr(data, feature)
        if val is None:
            val = DEFAULT_VALUES[feature]
        input_values.append(val)

    # Get prediction
    probability = predict_heart_disease(input_values)

    # Analyze features
    feature_analyses = []
    for i, feature in enumerate(FEATURE_NAMES):
        analysis = analyze_feature_ar(feature, input_values[i])
        feature_analyses.append(analysis)

    # Sort: warnings first
    feature_analyses.sort(key=lambda x: 0 if x['status'] == 'warning' else 1)

    # Generate explanation
    explanation = generate_arabic_explanation(probability, feature_analyses)

    return {
        'probability': probability,
        'risk_percentage': int(probability * 100),
        'prediction': 1 if probability >= 0.5 else 0,
        'explanation': explanation,
        'feature_analyses': feature_analyses,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


@app.post("/ocr-extract")
async def ocr_extract(file: UploadFile = File(...)):
    image_bytes = await file.read()
    processed_img = preprocess_image_for_ocr(image_bytes)

    try:
        # Try Arabic first, then English
        raw_text = pytesseract.image_to_string(processed_img, lang="ara+eng")
        extracted = extract_values_from_ocr(raw_text)
    except Exception as e:
        print(f"OCR error: {e}")
        extracted = {}

    # Fill missing with defaults
    complete_values = {}
    for field in DEFAULT_VALUES:
        complete_values[field] = extracted.get(field, DEFAULT_VALUES[field])

    return {
        "complete_values": complete_values,
        "extracted_values": extracted,
        "fields_found": list(extracted.keys())
    }


# -----------------------------
# HTML Page - Arabic Interface
# -----------------------------
def get_html_page():
    return """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>نظام التنبؤ بأمراض القلب - شرح ذكي</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', 'Tahoma', system-ui, sans-serif;
            background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container { max-width: 1400px; margin: 0 auto; }

        /* Header */
        .header {
            text-align: center;
            margin-bottom: 30px;
        }

        .header h1 {
            color: white;
            font-size: 2rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .header p {
            color: #a0c4ff;
            font-size: 0.9rem;
        }

        /* Cards */
        .card {
            background: white;
            border-radius: 20px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.15);
        }

        .card h2 {
            color: #1a202c;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
            font-size: 1.2rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        /* Two columns */
        .two-columns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        /* Form grid */
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
            gap: 10px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        .form-group label {
            font-weight: 600;
            color: #4a5568;
            font-size: 0.7rem;
            margin-bottom: 4px;
        }

        .form-group input, .form-group select {
            padding: 8px 10px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            font-size: 0.85rem;
        }

        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }

        /* Buttons */
        .btn-predict {
            grid-column: 1 / -1;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px;
            border-radius: 12px;
            font-size: 1rem;
            font-weight: bold;
            cursor: pointer;
            margin-top: 15px;
        }

        .btn-predict:hover { opacity: 0.9; transform: scale(1.01); }

        /* Risk card */
        .risk-card {
            border-radius: 16px;
            padding: 15px;
            margin-bottom: 20px;
            text-align: center;
        }

        .risk-high { background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%); }
        .risk-medium { background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%); }
        .risk-low { background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); }

        .risk-percentage {
            font-size: 3rem;
            font-weight: bold;
            margin: 10px 0;
        }

        /* Gauge */
        .gauge-container {
            width: 100%;
            background: #e2e8f0;
            border-radius: 20px;
            height: 25px;
            margin: 15px 0;
            overflow: hidden;
        }

        .gauge-fill {
            height: 100%;
            background: linear-gradient(90deg, #48bb78, #ecc94b, #f56565);
            border-radius: 20px;
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 10px;
            color: white;
            font-weight: bold;
            font-size: 0.7rem;
        }

        /* Features grid */
        .features-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 10px;
            margin-top: 15px;
        }

        .feature-card {
            background: #f7fafc;
            border-radius: 12px;
            padding: 10px;
            border-right: 4px solid #cbd5e0;
        }

        .feature-card.warning {
            border-right-color: #f56565;
            background: #fff5f5;
        }

        .feature-card.good {
            border-right-color: #48bb78;
            background: #f0fff4;
        }

        .feature-header {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 5px;
        }

        .feature-icon { font-size: 1.2rem; }
        .feature-name { font-weight: bold; color: #2d3748; font-size: 0.85rem; }
        .feature-value { font-size: 1rem; font-weight: 600; margin: 5px 0; }

        .feature-status {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 20px;
            font-size: 0.65rem;
            font-weight: bold;
        }

        .status-warning { background: #fed7d7; color: #c53030; }
        .status-good { background: #c6f6d5; color: #276749; }
        .status-info { background: #bee3f8; color: #2c5282; }

        /* Recommendations */
        .recommendations-list {
            list-style: none;
            padding: 0;
        }

        .recommendations-list li {
            padding: 8px 10px;
            margin: 6px 0;
            background: #f7fafc;
            border-radius: 10px;
            font-size: 0.85rem;
        }

        /* Improvement meter */
        .improvement-meter {
            background: #edf2f7;
            border-radius: 12px;
            padding: 12px;
            margin-top: 15px;
        }

        .improvement-bar {
            height: 6px;
            background: #e2e8f0;
            border-radius: 3px;
            margin: 8px 0;
            overflow: hidden;
        }

        .improvement-fill {
            height: 100%;
            background: #48bb78;
            border-radius: 3px;
            transition: width 0.5s ease;
        }

        /* Upload area */
        .upload-area {
            border: 2px dashed #cbd5e1;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            cursor: pointer;
            background: #f8fafc;
        }

        .upload-area:hover {
            background: #f1f5f9;
            border-color: #667eea;
        }

        #ocr-preview {
            max-width: 100%;
            margin-top: 10px;
            border-radius: 10px;
            display: none;
        }

        .btn-secondary {
            width: 100%;
            padding: 10px;
            background: #48bb78;
            color: white;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            margin-top: 10px;
            font-weight: bold;
        }

        /* Loading */
        .loading { text-align: center; padding: 30px; display: none; }
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid #e2e8f0;
            border-top-color: #667eea;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin: 0 auto 10px;
        }

        @keyframes spin { to { transform: rotate(360deg); } }

        /* Info box */
        .info-box {
            background: #e6f7ff;
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 15px;
            font-size: 0.85rem;
            line-height: 1.5;
        }

        /* Mobile */
        @media (max-width: 768px) {
            .two-columns { grid-template-columns: 1fr; }
            .header h1 { font-size: 1.5rem; }
            .risk-percentage { font-size: 2rem; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>❤️ نظام التنبؤ بأمراض القلب</h1>
        <p>تحليل ذكي مع تفسيرات مبسطة | Smart Predictions with Simple Explanations</p>
    </div>

    <div class="two-columns">
        <!-- Left Column: Input Form -->
        <div class="card">
            <h2>
                <span>📝</span> إدخال بيانات المريض
            </h2>
            <form id="predict-form">
                <div class="form-grid">
                    <div class="form-group">
                        <label>العمر (سنوات)</label>
                        <input type="number" name="age" value="55" step="1">
                    </div>
                    <div class="form-group">
                        <label>الجنس</label>
                        <select name="sex">
                            <option value="1">ذكر</option>
                            <option value="0">أنثى</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>نوع ألم الصدر</label>
                        <select name="cp">
                            <option value="0">0 - ذبحة نموذجية</option>
                            <option value="1" selected>1 - ذبحة غير نموذجية</option>
                            <option value="2">2 - ألم غير ذبحي</option>
                            <option value="3">3 - بدون أعراض</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>ضغط الدم (مم زئبق)</label>
                        <input type="number" name="trestbps" value="130" step="1">
                    </div>
                    <div class="form-group">
                        <label>الكوليسترول (ملجم/دل)</label>
                        <input type="number" name="chol" value="240" step="1">
                    </div>
                    <div class="form-group">
                        <label>سكر الصائم > 120</label>
                        <select name="fbs">
                            <option value="0">لا</option>
                            <option value="1">نعم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>رسم القلب</label>
                        <select name="restecg">
                            <option value="0">0 - طبيعي</option>
                            <option value="1" selected>1 - تشوهات</option>
                            <option value="2">2 - تضخم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>أقصى معدل نبض</label>
                        <input type="number" name="thalach" value="150" step="1">
                    </div>
                    <div class="form-group">
                        <label>ألم الصدر بالرياضة</label>
                        <select name="exang">
                            <option value="0">لا</option>
                            <option value="1">نعم</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>انخفاض ST (مم)</label>
                        <input type="number" name="oldpeak" value="1.0" step="0.1">
                    </div>
                    <div class="form-group">
                        <label>ميل ST</label>
                        <select name="slope">
                            <option value="0">0 - صاعد</option>
                            <option value="1" selected>1 - مسطح</option>
                            <option value="2">2 - هابط</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>الأوعية المسدودة (0-4)</label>
                        <input type="number" name="ca" value="0" step="1" min="0" max="4">
                    </div>
                    <div class="form-group">
                        <label>حالة الثلاسيميا</label>
                        <select name="thal">
                            <option value="1">1 - طبيعي</option>
                            <option value="2" selected>2 - عيب ثابت</option>
                            <option value="3">3 - عيب قابل للعكس</option>
                        </select>
                    </div>
                    <button type="submit" class="btn-predict">🔬 تحليل صحتي</button>
                </div>
            </form>

            <!-- OCR Upload -->
            <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid #e2e8f0;">
                <h3 style="font-size: 0.85rem; margin-bottom: 10px;">📷 أو ارفع تقرير طبي</h3>
                <div class="upload-area" onclick="document.getElementById('ocr-file').click()">
                    <label>📁 اضغط لاختيار صورة التقرير</label>
                    <input type="file" id="ocr-file" accept="image/*" style="display:none">
                </div>
                <img id="ocr-preview" alt="معاينة">
                <button class="btn-secondary" id="ocr-btn" disabled>🔍 استخراج البيانات</button>
            </div>
        </div>

        <!-- Right Column: Results -->
        <div class="card">
            <h2>
                <span>📊</span> نتيجة التحليل
            </h2>
            <div id="results-container">
                <div style="text-align: center; color: #718096; padding: 50px 20px;">
                    <div style="font-size: 3rem; margin-bottom: 15px;">❤️</div>
                    <p>أدخل بيانات المريض واضغط "تحليل صحتي"</p>
                    <p style="font-size: 0.75rem; margin-top: 10px;">Enter patient data and click "Analyze My Health"</p>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    // Form submission
    document.getElementById('predict-form').addEventListener('submit', async (e) => {
        e.preventDefault();

        const formData = new FormData(e.target);
        const data = {};
        formData.forEach((value, key) => { data[key] = parseFloat(value); });

        // Show loading
        const container = document.getElementById('results-container');
        container.innerHTML = `
            <div class="loading" style="display:block;">
                <div class="spinner"></div>
                <p>جاري تحليل البيانات...</p>
            </div>
        `;

        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();
        displayResults(result);
    });

    function displayResults(result) {
        const container = document.getElementById('results-container');
        const exp = result.explanation;
        const riskClass = exp.level === 'high' ? 'risk-high' : (exp.level === 'medium' ? 'risk-medium' : 'risk-low');

        // Build feature cards
        let featuresHtml = '';
        for (const f of result.feature_analyses) {
            const cardClass = f.status === 'warning' ? 'warning' : (f.status === 'good' ? 'good' : '');
            const statusClass = f.status === 'warning' ? 'status-warning' : (f.status === 'good' ? 'status-good' : 'status-info');

            featuresHtml += `
                <div class="feature-card ${cardClass}">
                    <div class="feature-header">
                        <span class="feature-icon">${f.icon}</span>
                        <span class="feature-name">${f.name}</span>
                    </div>
                    <div class="feature-value">${f.display_value}</div>
                    <span class="feature-status ${statusClass}">${f.status_text}</span>
                </div>
            `;
        }

        // Build recommendations
        let recsHtml = '';
        for (const rec of exp.recommendations) {
            recsHtml += `<li>${rec}</li>`;
        }

        const improvement = 100 - exp.percentage;

        container.innerHTML = `
            <!-- Risk Card -->
            <div class="risk-card ${riskClass}">
                <div class="risk-percentage">${exp.percentage}%</div>
                <div class="gauge-container">
                    <div class="gauge-fill" style="width: ${exp.percentage}%">${exp.percentage}%</div>
                </div>
                <div style="font-size: 1.1rem; font-weight: bold;">${exp.main_message}</div>
                <p style="margin-top: 10px; font-size: 0.85rem;">${exp.detail}</p>
            </div>

            <!-- Understanding box -->
            <div class="info-box">
                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 8px;">
                    <span style="font-size: 1.2rem;">📖</span>
                    <strong>ماذا تعني هذه النتيجة؟</strong>
                </div>
                <p>${getInterpretation(exp.level, exp.percentage)}</p>
            </div>

            <!-- Recommendations -->
            <div style="margin-bottom: 15px;">
                <h3 style="margin-bottom: 10px; font-size: 1rem;">💡 توصيات</h3>
                <ul class="recommendations-list">${recsHtml}</ul>
            </div>

            <!-- Feature Analysis -->
            <div>
                <h3 style="margin-bottom: 10px; font-size: 1rem;">🔍 تحليل المؤشرات الصحية</h3>
                <div class="features-grid">${featuresHtml}</div>
            </div>

            <!-- Improvement Potential -->
            <div class="improvement-meter">
                <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                    <span>📈 فرصة التحسين</span>
                    <span>${improvement}%</span>
                </div>
                <div class="improvement-bar">
                    <div class="improvement-fill" style="width: ${improvement}%"></div>
                </div>
                <p style="font-size: 0.7rem; margin-top: 8px;">مع تغيير نمط الحياة، يمكن تقليل المخاطر بنسبة تصل إلى ${improvement}%</p>
            </div>
        `;

        container.scrollIntoView({ behavior: 'smooth' });
    }

    function getInterpretation(level, percentage) {
        if (level === 'high') {
            return `نسبة الخطورة ${percentage}% تعني أن ${percentage} من كل 100 شخص لديهم نفس المؤشرات الصحية يعانون من أمراض القلب. الخبر الجيد أن معظم عوامل الخطورة يمكن تحسينها بتغيير نمط الحياة والعلاج المناسب.`;
        } else if (level === 'medium') {
            return `نسبة الخطورة ${percentage}% تعتبر متوسطة. هناك فرصة للتحسين من خلال اتباع نمط حياة صحي ومتابعة الطبيب.`;
        } else {
            return `نسبة الخطورة ${percentage}% منخفضة - هذا ممتاز! استمر في الحفاظ على عاداتك الصحية وقم بفحوصات دورية.`;
        }
    }

    // OCR handling
    const fileInput = document.getElementById('ocr-file');
    const preview = document.getElementById('ocr-preview');
    const ocrBtn = document.getElementById('ocr-btn');

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            preview.src = ev.target.result;
            preview.style.display = 'block';
            ocrBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    });

    ocrBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) return;

        ocrBtn.disabled = true;
        ocrBtn.textContent = 'جاري المعالجة...';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/ocr-extract', { method: 'POST', body: formData });
            const data = await response.json();

            for (const [field, value] of Object.entries(data.complete_values)) {
                const input = document.querySelector(`[name="${field}"]`);
                if (input) input.value = value;
            }

            alert('✅ تم استخراج البيانات بنجاح! اضغط "تحليل صحتي" لعرض النتيجة.');
        } catch (err) {
            alert('خطأ: ' + err.message);
        } finally {
            ocrBtn.disabled = false;
            ocrBtn.textContent = '🔍 استخراج البيانات';
        }
    });
</script>
</body>
</html>
    """


# -----------------------------
# Run the app
# -----------------------------
if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print("🚀 نظام التنبؤ بأمراض القلب - Heart Disease Predictor")
    print("=" * 60)
    print(f"📍 الخادم يعمل على: http://localhost:8000")
    print(f"📍 Server running at: http://localhost:8000")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)













