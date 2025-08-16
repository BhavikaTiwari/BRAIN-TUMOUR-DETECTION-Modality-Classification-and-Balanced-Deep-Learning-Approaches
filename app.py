import os
import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import joblib  

app = Flask(__name__)

scan_model = load_model('brain_tumor_model.h5')

severity_model = joblib.load(r"D:\brain tumor project\reports_data\severity_model.pkl")
print("Model type:", type(severity_model))  # Should print RandomForestClassifier

encoder_path = r"D:\brain tumor project\reports_data\tumor_type_encoder.pkl"
if os.path.exists(encoder_path):
    encoder = joblib.load(encoder_path)
    print("Loaded Tumor Type Encoder. Classes:", encoder.classes_)
else:
    print("ERROR: Tumor Type Encoder not found!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_image', methods=['POST'])
def predict_image():
    try:
        if 'scan_image' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        
        scan_image = request.files['scan_image']
        
        if scan_image.filename == '':
            return jsonify({"error": "No selected file"}), 400
        
        img_path = "temp_scan.jpg"
        scan_image.save(img_path)

        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

        prediction = scan_model.predict(img_array)
        tumor_classes = ["No Tumor", "Glioma", "Meningioma", "Pituitary"]
        predicted_tumor_type = tumor_classes[np.argmax(prediction)]


        return jsonify({
            "predicted_tumor_type": predicted_tumor_type,
            "confidence": f"{np.max(prediction) * 100:.2f}%"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

@app.route('/predict_report', methods=['POST'])
def predict_report():
    try:
        doctor_name = request.form.get('doctor_name')
        patient_name = request.form.get('patient_name')
        age = int(request.form.get('age', 0))

        symptoms = request.form.getlist('symptoms')  
        tumor_width = float(request.form.get('tumor_width', 0))
        tumor_height = float(request.form.get('tumor_height', 0))
        tumor_size = tumor_width * tumor_height

        tumor_type = request.form.get('tumor_type', 'Glioma')
        tumor_type_encoded = encoder.transform([tumor_type])[0]

        input_features = np.array([[age, tumor_size, int("Headache" in symptoms), 
                                    int("Seizures" in symptoms), int("Vision Problems" in symptoms), 
                                    int("Nausea" in symptoms), int("Memory Loss" in symptoms), 
                                    tumor_type_encoded]])

        input_df = pd.DataFrame(input_features, columns=["Age", "Tumor_Size", "Headache", 
                                                         "Seizures", "Vision_Problems", "Nausea", 
                                                         "Memory_Loss", "Tumor_Type"])
        
        severity_prediction = severity_model.predict(input_df)[0]

        next_steps = {
            "Mild": [
                "Regular monitoring with follow-up scans.",
                "Maintain a healthy lifestyle.",
                "Take prescribed medications if necessary."
            ],
            "Moderate": [
                "Consult a neurologist or oncologist.",
                "Further diagnostic tests (MRI, biopsy) might be required.",
                "Medications or radiation therapy could be recommended."
            ],
            "Severe": ["Immediate medical attention is needed.",
                "Hospitalization, surgery, chemotherapy, or radiation therapy may be required.",
                "Supportive care is also necessary."
            ]
        }
        
        recommended_steps = next_steps.get(severity_prediction, ["Consult a specialist for further evaluation."])

        return render_template('index.html', 
                               doctor_name=doctor_name, 
                               patient_name=patient_name, 
                               severity=severity_prediction,
                               next_steps=recommended_steps)
    except Exception as e:
        print("Error in predict_report:", str(e))
        return render_template('index.html', error=str(e))
    
if __name__ == "__main__":
    app.run(debug=True, port=5001)