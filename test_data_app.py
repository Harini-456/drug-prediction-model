import gradio as gr
import joblib
import os
import matplotlib.pyplot as plt

model_path = os.path.join("model", "drug_pipeline.joblib")
pipe = joblib.load(model_path)

# Ensure result folder exists
RESULT_DIR = "result"
os.makedirs(RESULT_DIR, exist_ok=True)

# Load models from the relative 'model' directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
pipe = joblib.load(os.path.join(MODEL_DIR, "drug_pipeline.joblib"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.joblib"))


def predict(age, sex, bp, cholesterol, na_to_k):
    # Validate input
    if None in [age, sex, bp, cholesterol, na_to_k]:
        return "Please fill all fields.", None

    # Encode categorical inputs
    sex_encoded = encoders['sex_encoder'].transform([sex])[0]
    bp_encoded = encoders['bp_encoder'].transform([bp])[0]
    chol_encoded = encoders['chol_encoder'].transform([cholesterol])[0]

    # Predict
    X = [[age, sex_encoded, bp_encoded, chol_encoded, na_to_k]]
    result = pipe.predict(X)[0]

    # Save result as text file
    text_filename = os.path.join(RESULT_DIR, f"result_{age}_{sex}_{bp}_{cholesterol}_{na_to_k}.txt")
    with open(text_filename, "w") as f:
        f.write(f"Prediction: {result}")

    # Create result image
    image_path = os.path.join(RESULT_DIR, f"result_{age}_{sex}_{bp}_{cholesterol}_{na_to_k}.png")
    plt.figure(figsize=(4, 3))
    plt.text(0.5, 0.5, f"Predicted Drug:\n{result}", ha="center", va="center", fontsize=16)
    plt.axis("off")
    plt.savefig(image_path, bbox_inches="tight")
    plt.close()

    # Return both text and image
    return f"Predicted Drug: {result}", image_path

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Radio(["F", "M"], label="Sex"),
        gr.Radio(["LOW", "NORMAL", "HIGH"], label="BP"),
        gr.Radio(["NORMAL", "HIGH"], label="Cholesterol"),
        gr.Number(label="Na_to_K")
    ],
    outputs=["text", "image"],
    title="Drug Prediction System"
)

demo.launch()
