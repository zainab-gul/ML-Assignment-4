import joblib
import gradio as gr

from text_utils import clean_text  # noqa: F401  (needed so joblib can load the model)

model = joblib.load("model.pkl")

LABELS = {0: "Hate speech", 1: "Offensive language", 2: "Neither"}


def predict(text):
    if not text or not text.strip():
        return "Please type some text first.", {}

    pred = int(model.predict([text])[0])
    verdict = LABELS[pred]

    # Some models (like LinearSVC) cannot give probabilities.
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        scores = {LABELS[int(c)]: float(p) for c, p in zip(model.classes_, probs)}
    else:
        scores = {verdict: 1.0}

    return verdict, scores


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=4, label="Enter a tweet / sentence"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Label(label="Confidence", num_top_classes=3),
    ],
    title="Hate Speech and Offensive Language Detector",
    description=(
        "AIC354 Semester Project. Classifies text as Hate speech, "
        "Offensive language, or Neither. Trained on the Davidson et al. "
        "Twitter dataset (24,783 tweets). Predictions can be wrong."
    ),
    examples=[
        ["Have a great day, see you at the meeting tomorrow"],
        ["You are such a stupid idiot"],
    ],
)

if __name__ == "__main__":
    demo.launch()
