from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load ML model
model = joblib.load("lumbar_model.pkl")

@app.route("/")
def home():
    return "Posture AI API Running"

@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data = request.json["session_data"]

    predictions = []

    for row in data:
        features = np.array([
            row["neck"],
            row["back"],
            row["shoulder"]
        ]).reshape(1, -1)

        pred = model.predict(features)[0]
        predictions.append(int(pred))

    risk_score = sum(predictions) / len(predictions)

    return jsonify({
        "lumbar_spondylosis_risk": round(risk_score, 2),
        "classification": "Abnormal" if risk_score > 0.5 else "Normal"
    })

if __name__ == "__main__":
    app.run(debug=True)