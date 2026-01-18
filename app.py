# gradio app 

import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the Model
with open("diabetes_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, 
                     insulin, bmi, dpf, age):

    bmi_cat = pd.cut([bmi], 
                     bins=[0, 18.5, 24.9, 29.9, float('inf')], 
                     labels=['Underweight', 'Normal', 'Overweight', 'Obese'])[0]

    # Pack inputs into a DataFrame
    # The column names must match your CSV file exactly
    input_df = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness, 
        insulin, bmi, dpf, age, bmi_cat
    ]], columns=[
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'BMI_Cat'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    result = "Diabetic , Please contact a certified doctor.  " if prediction == 1 else "Healthy    "
    
    # Return formatted result
    return f" Prediction: {result}        (Risk Probability: {probability:.2%} )"

# 3. The App Interface
inputs = [
    gr.Number(label="Pregnancies", value=0),
    gr.Number(label="Glucose Level", value=120),
    gr.Number(label="Blood Pressure (mm Hg)", value=70),
    gr.Number(label="Skin Thickness (mm)", value=20),
    gr.Number(label="Insulin Level (mu U/ml)", value=80),
    gr.Number(label="BMI (Weight in kg/(m)^2)", value=25.0),
    gr.Number(label="Diabetes Pedigree Function", value=0.5),
    gr.Number(label="Age (Years)", value=30)
]

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs="text", 
    title="Diabetec Care",
    description="Enter the patient's information."
)

# if __name__ == "__main__":
app.launch(share=True)
