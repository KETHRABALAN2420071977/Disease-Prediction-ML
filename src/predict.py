import pickle
import numpy as np

model = pickle.load(open("../models/disease_model.pkl", "rb"))
encoder = pickle.load(open("../models/label_encoder.pkl", "rb"))
feature_names = pickle.load(open("../models/feature_names.pkl", "rb"))

print("\n" + "=" * 60)
print("        DISEASE PREDICTION SYSTEM")
print("=" * 60)

print("\nEnter symptoms separated by commas")
print("Example:")
print("high_fever, headache, nausea, vomiting\n")

user_input = input("Enter Symptoms: ")

user_symptoms = user_input.split(",")

user_symptoms = [symptom.strip().lower() for symptom in user_symptoms]

input_data = [0] * len(feature_names)

invalid_symptoms = []

for symptom in user_symptoms:

    if symptom in feature_names:
        index = feature_names.index(symptom)
        input_data[index] = 1

    else:
        invalid_symptoms.append(symptom)

if len(invalid_symptoms) > 0:

    print("\nInvalid Symptoms:")
    
    for symptom in invalid_symptoms:
        print("-", symptom)

input_data = np.array(input_data).reshape(1, -1)

prediction = model.predict(input_data)

probability = model.predict_proba(input_data)

confidence = np.max(probability) * 100

predicted_disease = encoder.inverse_transform(prediction)

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(f"\nPredicted Disease: {predicted_disease[0]}")

print(f"Confidence Score: {confidence:.2f}%")

# Top 3 predictions
top3_indices = np.argsort(probability[0])[-3:][::-1]

print("\nTop 3 Possible Diseases:\n")

for idx in top3_indices:

    disease = encoder.inverse_transform([idx])[0]

    prob = probability[0][idx] * 100

    print(f"{disease} --> {prob:.2f}%")

print("\n" + "=" * 60)