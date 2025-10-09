import gradio as gr
import joblib

# Load trained model
pipe = joblib.load("../model/drug_pipeline.joblib")
encoders = joblib.load("../model/encoders.joblib")

def predict(age, sex, bp, cholesterol, na_to_k):
    # Encode categorical inputs
    sex_encoded = encoders['sex_encoder'].transform([sex])[0]
    bp_encoded = encoders['bp_encoder'].transform([bp])[0]
    chol_encoded = encoders['chol_encoder'].transform([cholesterol])[0]
    # Prepare input for model
    X = [[age, sex_encoded, bp_encoded, chol_encoded, na_to_k]]
    # Predict
    return pipe.predict(X)[0]

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Radio(["F", "M"], label="Sex"),
        gr.Radio(["LOW", "NORMAL", "HIGH"], label="BP"),
        gr.Radio(["NORMAL", "HIGH"], label="Cholesterol"),
        gr.Number(label="Na_to_K")
    ],
    outputs="text",
    title="Drug Prediction"
)

demo.launch()