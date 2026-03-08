from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load pipeline
pipeline = joblib.load("fraud_pipeline.pkl")

@app.route("/")
def home():
    return "Fraud Detection API is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = np.array(data["features"]).reshape(1, -1)

    prob = pipeline.predict_proba(features)[0][1]
    prediction = pipeline.predict(features)[0]

    return jsonify({
        "fraud": bool(prediction),
        "probability": float(prob)
    })

if __name__ == "__main__":
    app.run(debug=True)