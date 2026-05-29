from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)



df = pd.read_csv("../data/processed/cleaned_training.csv")



X = df.drop("prognosis", axis=1)
y = df["prognosis"]



encoder = LabelEncoder()

y = encoder.fit_transform(y)



model = joblib.load("../models/disease_model.pkl")



symptoms = X.columns.tolist()



severity_map = {

    "Fungal infection": "Minor",
    "Allergy": "Minor",
    "GERD": "Minor",
    "Chronic cholestasis": "Major",
    "Drug Reaction": "Major",
    "Peptic ulcer disease": "Major",
    "AIDS": "Major",
    "Diabetes": "Major",
    "Gastroenteritis": "Minor",
    "Bronchial Asthma": "Major",
    "Hypertension": "Major"

}

# ==============================
# SPECIALIST MAPPING
# ==============================

specialist_map = {

    "GERD": "Gastroenterologist",
    "Peptic ulcer disease": "Gastroenterologist",
    "Diabetes": "Diabetologist",
    "Bronchial Asthma": "Pulmonologist",
    "Hypertension": "Cardiologist",
    "Allergy": "General Physician",
    "Fungal infection": "Dermatologist"

}

# ==============================
# HOME PAGE
# ==============================

@app.route("/", methods=["GET", "POST"])

def home():

    if request.method == "POST":

        # Selected symptoms
        selected_symptoms = request.form.getlist("symptoms")

        # Create input vector
        input_data = [0] * len(symptoms)

        for symptom in selected_symptoms:

            if symptom in symptoms:

                index = symptoms.index(symptom)

                input_data[index] = 1

        # Prediction
        prediction_encoded = model.predict([input_data])[0]

        # Convert number to disease name
        prediction = encoder.inverse_transform(
            [prediction_encoded]
        )[0]

        # Severity
        severity = severity_map.get(
            prediction,
            "Consult Doctor"
        )

        # Specialist
        specialist = specialist_map.get(
            prediction,
            "General Physician"
        )

        return render_template(

            "result.html",

            prediction=prediction,
            severity=severity,
            specialist=specialist

        )

    return render_template(

        "index.html",

        symptoms=symptoms

    )

# ==============================
# DOCTOR PAGE
# ==============================

@app.route("/doctor")

def doctor():

    doctors = [

        {

            "name": "Dr. Rajesh Kumar",
            "specialist": "Gastroenterologist",
            "hospital": "Apollo Hospital"

        },

        {

            "name": "Dr. Priya Sharma",
            "specialist": "General Physician",
            "hospital": "Fortis Hospital"

        },

        {

            "name": "Dr. Arun Vijay",
            "specialist": "Cardiologist",
            "hospital": "SIMS Hospital"

        }

    ]

    return render_template(

        "doctor.html",

        doctors=doctors

    )



if __name__ == "__main__":

    app.run(debug=True)