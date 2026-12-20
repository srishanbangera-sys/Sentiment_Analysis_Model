# ============================================================
# EMOTION DETECTION - PREDICTION
# ============================================================


from math import isfinite
from pathlib import Path


try:
    text = input("\nEnter a sentence: ").strip()
except EOFError:
    raise SystemExit("Please enter a non-empty sentence.") from None
if not text:
    raise SystemExit("Please enter a non-empty sentence.")

ARTIFACTS_DIR = Path(__file__).resolve().parent
required_artifacts = ("tokenizer.pkl", "emotion_mapping.pkl", "emotion_lstm_model.keras")
missing_artifacts = [name for name in required_artifacts if not (ARTIFACTS_DIR / name).is_file()]
if missing_artifacts:
    raise SystemExit(
        "Missing prediction artifacts: " + ", ".join(missing_artifacts)
        + ". Place the matching files beside predict.py."
    )


# Import TensorFlow.
# Used to load our trained LSTM model.
import tensorflow as tf


# Import pickle.
# Used to load the tokenizer and emotion mapping.
import pickle


# ============================================================
# 2. LOAD TOKENIZER
# ============================================================

with (ARTIFACTS_DIR / "tokenizer.pkl").open("rb") as file:

    tokenizer = pickle.load(file)


# ============================================================
# 3. LOAD EMOTION MAPPING
# ============================================================

with (ARTIFACTS_DIR / "emotion_mapping.pkl").open("rb") as file:

    emotion_to_number = pickle.load(file)


# ============================================================
# 4. CREATE REVERSE MAPPING
# ============================================================

# Our model predicts a number.
#
# Example:
#
# 0 → anger
# 1 → fear
# 2 → joy
#
# We need to convert the number back
# into the emotion name.

number_to_emotion = {
    number: emotion
    for emotion, number in emotion_to_number.items()
}


# ============================================================
# 5. MAXIMUM SENTENCE LENGTH
# ============================================================

MAX_LENGTH = 50


# ============================================================
# 7. TOKENIZE THE TEXT
# ============================================================

sequence = tokenizer.texts_to_sequences(
    [text]
)
unknown_token = tokenizer.word_index.get(tokenizer.oov_token)
if not any(token != unknown_token for token in sequence[0][:MAX_LENGTH]):
    raise SystemExit("No recognized words in the sentence. Try different wording.")


# ============================================================
# 8. PAD THE SEQUENCE
# ============================================================

padded_sequence = tf.keras.preprocessing.sequence.pad_sequences(
    sequence,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


# ============================================================
# 9. MAKE PREDICTION
# ============================================================

model = tf.keras.models.load_model(
    str(ARTIFACTS_DIR / "emotion_lstm_model.keras")
)
prediction = model.predict(
    padded_sequence,
    verbose=0
)


# ============================================================
# 10. FIND THE PREDICTED EMOTION
# ============================================================

if prediction.ndim != 2 or prediction.shape[0] != 1 or prediction.shape[1] == 0:
    raise SystemExit("The model returned an unexpected output shape. Check the model artifact.")

if not all(isfinite(float(score)) for score in prediction[0]):
    raise SystemExit("The model returned invalid scores. Try a different input or model artifact.")

if set(number_to_emotion) != set(range(prediction.shape[1])) or len(number_to_emotion) != len(emotion_to_number):
    raise SystemExit("The model and emotion mapping do not match. Use artifacts from the same training run.")

predicted_number = prediction.argmax(
    axis=1
)[0]


predicted_emotion = number_to_emotion.get(predicted_number)
if predicted_emotion is None:
    raise SystemExit("The model and emotion mapping do not match. Use artifacts from the same training run.")


# ============================================================
# 11. GET CONFIDENCE
# ============================================================

confidence = prediction[0][
    predicted_number
] * 100


# ============================================================
# 12. DISPLAY RESULT
# ============================================================

print("\n===================================")

print("Predicted Emotion:", predicted_emotion)

print("Confidence:", round(confidence, 2), "%")

print("===================================")
