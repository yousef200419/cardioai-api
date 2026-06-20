# =============================================================
#  Cardiovascular Risk Prediction — Prediction Module  (v2)
#  Now accepts CLEAN field names — matches what you'll store
#  in Firestore. No need to know the model's internal column
#  names at all.
# =============================================================
#
#  HOW THE API SERVER (app_api.py) USES THIS:
#
#  from predict import predict_risk
#
#  result = predict_risk({
#      "age": 65,
#      "gender": "male",            # "male" or "female"
#      "bmi": 30.0,
#      "systolicBP": 145.0,
#      "diastolicBP": 90.0,
#      "hba1c": 6.5,
#      "creatinine": 1.1,
#      "glucose": 120.0,
#      "potassium": 4.2,
#      "sodium": 139.0,
#      "ethnicity": "white",        # white/black/hispanic/asian/other/unknown
#      "onStatin": True,
#      "onBPMedication": True,
#      "onAnticoagulant": False,
#      "onDiuretic": False,
#      "onNitrate": False,
#      "onAntiarrhythmic": False,
#      "hadBypass": False,
#      "hadStent": False,
#      "hadPacemaker": False,
#      "hadDefibrillator": False,
#      "hadValveSurgery": False,
#      "hadCarotidProcedure": False,
#      "hadPeripheralProcedure": False,
#  })
#
#  This EXACT shape is what should be stored in each patient's
#  Firestore document. See the explanation message for the full
#  Firestore schema.
# =============================================================

import pandas as pd
import numpy as np
import joblib
import os

_BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(_BASE_DIR, "models")

_DISEASES = ['heart_disease', 'stroke', 'hypertension', 'pad']
_DISEASE_LABELS = {
    'heart_disease': 'Heart Disease',
    'stroke':        'Stroke',
    'hypertension':  'Hypertension',
    'pad':           'Peripheral Artery Disease',
}

print("Loading cardiovascular risk models...")
_models       = {d: joblib.load(f"{_MODELS_DIR}/{d}_model.pkl") for d in _DISEASES}
_feature_cols = joblib.load(f"{_MODELS_DIR}/feature_names.pkl")
print("Models loaded successfully.")

# Dataset averages — used as defaults for any field the patient left blank
_CLEAN_DEFAULTS = {
    "age": 65.0, "gender": "male", "bmi": 28.8,
    "systolicBP": 131.5, "diastolicBP": 74.1,
    "hba1c": 6.05, "creatinine": 1.04, "glucose": 126.1,
    "potassium": 4.21, "sodium": 138.9, "ethnicity": "white",
    "onStatin": False, "onBPMedication": False, "onAnticoagulant": False,
    "onDiuretic": False, "onNitrate": False, "onAntiarrhythmic": False,
    "hadBypass": False, "hadStent": False, "hadPacemaker": False,
    "hadDefibrillator": False, "hadValveSurgery": False,
    "hadCarotidProcedure": False, "hadPeripheralProcedure": False,
}

_VALID_ETHNICITIES = {"white", "black", "hispanic", "asian", "other", "unknown"}


def _translate(clean: dict) -> dict:
    """
    Converts the CLEAN field names (the Firestore schema) into the
    exact internal feature names the trained models expect.
    This is the ONLY place that needs to change if the model's
    internal features ever change — nothing else does.
    """
    c = {**_CLEAN_DEFAULTS, **clean}

    gender_bin = 1 if str(c["gender"]).lower() == "male" else 0
    ethnicity  = str(c["ethnicity"]).lower()
    if ethnicity not in _VALID_ETHNICITIES:
        ethnicity = "other"

    internal = {
        "age":      c["age"],
        "gender":   gender_bin,
        "bmi":      c["bmi"],
        "systolic": c["systolicBP"],
        "diastolic": c["diastolicBP"],
        "lab_%_hemoglobin_a1c": c["hba1c"],
        "lab_creatinine":       c["creatinine"],
        "lab_glucose":          c["glucose"],
        "lab_potassium":        c["potassium"],
        "lab_sodium":           c["sodium"],
        "on_statin":         int(bool(c["onStatin"])),
        "on_bp_medication":  int(bool(c["onBPMedication"])),
        "on_anticoagulant":  int(bool(c["onAnticoagulant"])),
        "on_diuretic":       int(bool(c["onDiuretic"])),
        "on_nitrate":        int(bool(c["onNitrate"])),
        "on_antiarrhythmic": int(bool(c["onAntiarrhythmic"])),
        "had_bypass":               int(bool(c["hadBypass"])),
        "had_pci_stent":            int(bool(c["hadStent"])),
        "had_pacemaker":            int(bool(c["hadPacemaker"])),
        "had_defibrillator":        int(bool(c["hadDefibrillator"])),
        "had_valve_surgery":        int(bool(c["hadValveSurgery"])),
        "had_carotid_procedure":    int(bool(c["hadCarotidProcedure"])),
        "had_peripheral_procedure": int(bool(c["hadPeripheralProcedure"])),
        "ethnicity_white":    1 if ethnicity == "white"    else 0,
        "ethnicity_black":    1 if ethnicity == "black"    else 0,
        "ethnicity_hispanic": 1 if ethnicity == "hispanic" else 0,
        "ethnicity_other":    1 if ethnicity in ("other", "asian") else 0,
        "ethnicity_unknown":  1 if ethnicity == "unknown"  else 0,
    }

    # Derived features — must match exactly what train.py computed
    internal["high_bp_measured"] = int(
        internal["systolic"] >= 130 or internal["diastolic"] >= 80
    )
    internal["pulse_pressure"] = internal["systolic"] - internal["diastolic"]
    internal["medication_count"] = sum(internal[f] for f in [
        "on_statin", "on_bp_medication", "on_anticoagulant",
        "on_diuretic", "on_nitrate", "on_antiarrhythmic"
    ])
    internal["procedure_count"] = sum(internal[f] for f in [
        "had_bypass", "had_pci_stent", "had_pacemaker", "had_defibrillator",
        "had_valve_surgery", "had_carotid_procedure", "had_peripheral_procedure"
    ])
    internal["bmi_obese"]      = 1 if internal["bmi"] >= 30 else 0
    internal["bmi_overweight"] = 1 if 25 <= internal["bmi"] < 30 else 0

    return internal


def _risk_level(probability: float) -> str:
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Moderate"
    return "Low"


def predict_risk(patient_data: dict) -> dict:
    """
    Takes a patient profile using CLEAN field names (see docstring
    at top of file / Firestore schema) and returns risk probabilities
    for all 4 cardiovascular diseases.

    Returns
    -------
    dict — { "heart_disease": {...}, "stroke": {...},
             "hypertension": {...}, "pad": {...} }
    """
    internal = _translate(patient_data)
    row = pd.DataFrame([{col: internal.get(col, 0) for col in _feature_cols}])

    output = {}
    for disease in _DISEASES:
        prob = float(_models[disease].predict_proba(row)[0][1])
        output[disease] = {
            "label":       _DISEASE_LABELS[disease],
            "probability": round(prob, 4),
            "percentage":  round(prob * 100, 1),
            "risk_level":  _risk_level(prob),
        }
    return output


if __name__ == "__main__":
    test_patient = {
        "age": 65, "gender": "male", "bmi": 30.0,
        "systolicBP": 145.0, "diastolicBP": 90.0,
        "hba1c": 7.1, "creatinine": 1.2, "glucose": 135.0,
        "potassium": 4.3, "sodium": 139.0, "ethnicity": "white",
        "onStatin": True, "onBPMedication": True, "onAnticoagulant": True,
        "hadStent": True,
    }
    result = predict_risk(test_patient)
    print("\nTest Patient Risk Assessment:")
    print("=" * 45)
    for disease, info in result.items():
        bar = "#" * int(info['percentage'] / 5)
        print(f"  {info['label']:<30}: {info['percentage']:>5.1f}%  [{bar:<20}]  {info['risk_level']}")
