# ============================================================
# EMOTION DETECTION - FLASK APPLICATION
# ============================================================


# Import Flask.
# Flask is used to create our web application.
from math import isfinite
from pathlib import Path

from flask import Flask, render_template, request


# Import TensorFlow.
# Used to load our trained LSTM model.
import tensorflow as tf


# Import pickle.
# Used to load the tokenizer and emotion mapping.
import pickle


# ============================================================
# 1. CREATE FLASK APPLICATION
# ============================================================

app = Flask(__name__)
ARTIFACTS_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

model = tf.keras.models.load_model(
    str(ARTIFACTS_DIR / "emotion_lstm_model.keras")
)


# ============================================================
# 3. LOAD TOKENIZER
# ============================================================

with (ARTIFACTS_DIR / "tokenizer.pkl").open("rb") as file:

    tokenizer = pickle.load(file)


# ============================================================
# 4. LOAD EMOTION MAPPING
# ============================================================

with (ARTIFACTS_DIR / "emotion_mapping.pkl").open("rb") as file:

    emotion_to_number = pickle.load(file)


# ============================================================
# 5. CREATE REVERSE MAPPING
# ============================================================

# Convert:
#
# emotion → number
#
# into:
#
# number → emotion

number_to_emotion = {
    number: emotion
    for emotion, number in emotion_to_number.items()
}


# ============================================================
# 6. MAXIMUM SENTENCE LENGTH
# ============================================================

MAX_LENGTH = 50


# ============================================================
# 7. HOME PAGE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    # Store the user's text.
    text = ""

    # Store the predicted emotion.
    emotion = None

    # Store confidence.
    confidence = None


    # ========================================================
    # WHEN USER SUBMITS TEXT
    # ========================================================

    if request.method == "POST":

        # Get text from the HTML form.
        text = request.form.get("text", "").strip()
        if not text:
            return render_template(
                "index.html", text=text, emotion=None, confidence=None
            ), 400


        # ====================================================
        # TOKENIZATION
        # ====================================================

        sequence = tokenizer.texts_to_sequences(
            [text]
        )


        unknown_token = tokenizer.word_index.get(tokenizer.oov_token)
        if not any(token != unknown_token for token in sequence[0][:MAX_LENGTH]):
            return "No recognized words in the sentence. Try different wording.", 400


        # ====================================================
        # PADDING
        # ====================================================

        padded_sequence = tf.keras.preprocessing.sequence.pad_sequences(
            sequence,
            maxlen=MAX_LENGTH,
            padding="post",
            truncating="post"
        )


        # ====================================================
        # PREDICTION
        # ====================================================

        prediction = model.predict(
            padded_sequence,
            verbose=0
        )


        # ====================================================
        # FIND PREDICTED EMOTION
        # ====================================================

        # Reject incompatible artifacts before reporting an emotion or confidence.
        if (
            prediction.ndim != 2
            or prediction.shape[0] != 1
            or prediction.shape[1] == 0
            or set(number_to_emotion) != set(range(prediction.shape[1]))
            or len(number_to_emotion) != len(emotion_to_number)
            or not all(isfinite(float(score)) and 0 <= score <= 1 for score in prediction[0])
        ):
            app.logger.error("Emotion model returned invalid or incompatible predictions.")
            return "Prediction is temporarily unavailable. Check the model artifacts.", 503

        predicted_number = prediction.argmax(
            axis=1
        )[0]


        emotion = number_to_emotion[
            predicted_number
        ]


        # ====================================================
        # CALCULATE CONFIDENCE
        # ====================================================

        confidence = round(
            prediction[0][predicted_number] * 100,
            2
        )


    # ========================================================
    # SEND DATA TO HTML
    # ========================================================

    return render_template(
        "index.html",
        text=text,
        emotion=emotion,
        confidence=confidence
    )


# ============================================================
# 8. START FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(port=5002)


