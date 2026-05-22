from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)


# Chargement du modèle et des métadonnées
def load_model_and_scaler():
    """Charge le modèle, le scaler et les métadonnées"""
    try:
        # Trouver automatiquement le fichier du modèle
        model_files = [f for f in os.listdir('.') if f.startswith('meilleur_modele_') and f.endswith('.pkl')]
        if not model_files:
            raise FileNotFoundError("Aucun modèle trouvé. Veuillez d'abord entraîner le modèle.")

        model_path = model_files[0]
        model = joblib.load(model_path)

        # Charger les métadonnées
        metadata = joblib.load('model_metadata.pkl')

        # Charger le scaler si nécessaire
        scaler = None
        if metadata['scaled_model']:
            scaler_files = [f for f in os.listdir('.') if f.startswith('scaler_') and f.endswith('.pkl')]
            if scaler_files:
                scaler = joblib.load(scaler_files[0])

        return model, scaler, metadata
    except Exception as e:
        print(f"Erreur lors du chargement: {e}")
        return None, None, None


model, scaler, metadata = load_model_and_scaler()


def predict_diabetes(patient_data):
    """Fonction de prédiction"""
    required_features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                         'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    # Conversion en DataFrame
    patient_df = pd.DataFrame([patient_data])

    # Vérification des valeurs
    warnings = []
    if patient_df['Glucose'].iloc[0] < 70 or patient_df['Glucose'].iloc[0] > 300:
        warnings.append("Valeur de glucose anormale")
    if patient_df['BMI'].iloc[0] < 15 or patient_df['BMI'].iloc[0] > 50:
        warnings.append("IMC anormal")
    if patient_df['Age'].iloc[0] < 0 or patient_df['Age'].iloc[0] > 120:
        warnings.append("Âge anormal")

    # Standardisation si nécessaire
    if metadata['scaled_model'] and scaler is not None:
        patient_scaled = scaler.transform(patient_df)
        patient_final = patient_scaled
    else:
        patient_final = patient_df

    # Prédiction
    prediction = model.predict(patient_final)[0]

    # Probabilité
    probability = None
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(patient_final)[0]
        probability = {
            'non_diabetic': float(proba[0]),
            'diabetic': float(proba[1])
        }
        confidence = max(proba) * 100

    return {
        'prediction': int(prediction),
        'diagnostic': 'DIABÉTIQUE' if prediction == 1 else 'NON DIABÉTIQUE',
        'probability': probability,
        'confidence': confidence,
        'warnings': warnings
    }


@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('index.html', model_name=metadata['model_name'] if metadata else "Modèle")


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint pour les prédictions"""
    try:
        # Récupérer les données du formulaire
        data = {
            'Pregnancies': float(request.form['pregnancies']),
            'Glucose': float(request.form['glucose']),
            'BloodPressure': float(request.form['bloodpressure']),
            'SkinThickness': float(request.form['skinthickness']),
            'Insulin': float(request.form['insulin']),
            'BMI': float(request.form['bmi']),
            'DiabetesPedigreeFunction': float(request.form['dpf']),
            'Age': float(request.form['age'])
        }

        # Prédiction
        result = predict_diabetes(data)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    """Endpoint pour vérifier que l'API fonctionne"""
    return jsonify({'status': 'healthy', 'model': metadata['model_name'] if metadata else 'unknown'})


if __name__ == '__main__':
    app.run()