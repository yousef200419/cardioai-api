# =============================================================
#  CardioAI — API Server  (v2 — clean Firestore-friendly schema)
# =============================================================
#
#  REQUIRES:
#    pip install flask flask-cors
#
#  RUN:
#    python app_api.py
#    Listens on http://localhost:5000
#
#  Your web developer (Firebase/any language) calls these 2 endpoints:
#    POST http://localhost:5000/predict
#    POST http://localhost:5000/chat
# =============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
from predict import predict_risk
from chatbot import get_response

app = Flask(__name__)
CORS(app)


@app.route('/predict', methods=['POST'])
def predict():
    """
    REQUEST (JSON) — exact same shape you store in the Firestore
    'profile' field of each user document:
    {
        "age": 65, "gender": "male", "bmi": 30.0,
        "systolicBP": 145.0, "diastolicBP": 90.0,
        "hba1c": 7.1, "creatinine": 1.2, "glucose": 135.0,
        "potassium": 4.3, "sodium": 139.0, "ethnicity": "white",
        "onStatin": true, "onBPMedication": true, "onAnticoagulant": true,
        "onDiuretic": false, "onNitrate": false, "onAntiarrhythmic": false,
        "hadBypass": false, "hadStent": true, "hadPacemaker": false,
        "hadDefibrillator": false, "hadValveSurgery": false,
        "hadCarotidProcedure": false, "hadPeripheralProcedure": false
    }

    RESPONSE (JSON) — store this AS-IS in the 'riskScores' field:
    {
        "heart_disease": {"label": "Heart Disease", "probability": 0.73, "percentage": 73.0, "risk_level": "High"},
        "stroke":        {"label": "Stroke", "probability": 0.21, "percentage": 21.0, "risk_level": "Low"},
        "hypertension":  {"label": "Hypertension", "probability": 0.91, "percentage": 91.0, "risk_level": "High"},
        "pad":           {"label": "Peripheral Artery Disease", "probability": 0.18, "percentage": 18.0, "risk_level": "Low"}
    }
    """
    try:
        patient_data = request.get_json()
        if not patient_data:
            return jsonify({"error": "No patient data received"}), 400
        return jsonify(predict_risk(patient_data)), 200
    except Exception as e:
        print(f"Predict error: {e}")
        return jsonify({"error": "Failed to calculate risk scores"}), 500


@app.route('/chat', methods=['POST'])
def chat():
    """
    REQUEST (JSON):
    {
        "patient_profile": { ...same shape as /predict, plus "name"... },
        "risk_scores": { ...exact output from /predict, stored in Firestore... },
        "conversation": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help?"}
        ],
        "message": "What should I eat for breakfast?"
    }

    IMPORTANT: "conversation" must be EVERY previous message for this
    patient, pulled from their Firestore messages subcollection, in
    order, oldest first. Pass [] only if this is truly their first
    ever message. This is what makes the chatbot "remember" them.

    RESPONSE (JSON):
    { "reply": "..." }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received"}), 400

        reply = get_response(
            patient_profile = data.get("patient_profile", {}),
            risk_scores     = data.get("risk_scores", {}),
            conversation    = data.get("conversation", []),
            new_message     = data.get("message", ""),
        )
        return jsonify({"reply": reply}), 200
    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({"error": "Failed to get chatbot response"}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "CardioAI API is running"}), 200


if __name__ == '__main__':
    print("=" * 55)
    print("   CardioAI API Server")
    print("   GET  http://localhost:5000/health")
    print("   POST http://localhost:5000/predict")
    print("   POST http://localhost:5000/chat")
    print("=" * 55)
    app.run(host='0.0.0.0', port=5000, debug=True)
