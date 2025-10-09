import gradio as gr
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline

# Define paths relative to the current file
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULT_DIR = os.path.join(BASE_DIR, "result")

# Ensure the result folder exists
os.makedirs(RESULT_DIR, exist_ok=True)



# Load your existing pipeline
pipe = joblib.load("model/drug_pipeline.joblib")

# Re-save explicitly for portability
joblib.dump(pipe, "model/drug_pipeline_v2.joblib", compress=3)

print("Model and encoders loaded successfully!")

# Define prediction function
def predict(age, sex, bp, cholesterol, na_to_k):
    # Validate input
    if None in [age, sex, bp, cholesterol, na_to_k]:
        return "Please fill all fields.", None

    # Encode categorical inputs
    sex_encoded = encoders["sex_encoder"].transform([sex])[0]
    bp_encoded = encoders["bp_encoder"].transform([bp])[0]
    chol_encoded = encoders["chol_encoder"].transform([cholesterol])[0]

    # Prepare input and make prediction
    X = [[age, sex_encoded, bp_encoded, chol_encoded, na_to_k]]
    result = pipe.predict(X)[0]

    # Save result as text file
    text_filename = os.path.join(
        RESULT_DIR, f"result_{age}_{sex}_{bp}_{cholesterol}_{na_to_k}.txt"
    )
    with open(text_filename, "w") as f:
        f.write(f"Prediction: {result}")

    # Create result image
    image_path = os.path.join(
        RESULT_DIR, f"result_{age}_{sex}_{bp}_{cholesterol}_{na_to_k}.png"
    )
    plt.figure(figsize=(4, 3))
    plt.text(
        0.5, 0.5, f"Predicted Drug:\n{result}",
        ha="center", va="center", fontsize=16
    )
    plt.axis("off")
    plt.savefig(image_path, bbox_inches="tight")
    plt.close()

    return f"Predicted Drug: {result}", image_path


# Define Gradio Interface
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Radio(["F", "M"], label="Sex"),
        gr.Radio(["LOW", "NORMAL", "HIGH"], label="BP"),
        gr.Radio(["NORMAL", "HIGH"], label="Cholesterol"),
        gr.Number(label="Na_to_K"),
    ],
    outputs=["text", "image"],
    title="Drug Prediction System",
    description="Predicts the suitable drug based on patient details using a trained ML model."
)

# Launch the app
if __name__ == "__main__":
    demo.launch()
