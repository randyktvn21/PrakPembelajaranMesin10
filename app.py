# ============================================================
# FLASK WEB APP: KNN Customer Classification (One-Page Version)
# ============================================================

from flask import Flask, render_template, request
import numpy as np
import joblib
import os

# Pastikan path file model dan scaler tetap benar saat dijalankan di Railway
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

# Load model dan scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        try:
            gender = int(request.form['gender'])
            age = int(request.form['age'])
            income = float(request.form['income'])
            spending = float(request.form['spending'])

            # Preprocessing input
            input_data = np.array([[gender, age, income, spending]])
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)

            result = "Premium Customer" if prediction[0] == 1 else "Regular Customer"
        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('index.html', result=result)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host='0.0.0.0', port=port, debug=debug)
