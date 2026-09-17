# ============================================================
# EMOTION DETECTION USING RNN / LSTM
# ============================================================
#
# This project predicts the emotion of a sentence.
# We use LSTM, which is a type of RNN, to learn patterns
# from the sequence of words in the sentence.
#
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import tensorflow as tf
import pickle


# ============================================================
# 1. LOAD DATASET
# ============================================================
#
# We have separate training, validation and testing data.
# Training data is used to teach the model, validation data
# checks learning during training, and test data evaluates
# the final model.
#
# ============================================================

train_data = pd.read_csv(
    "dataset/train.txt",
    sep=";",
    header=None
)

train_data.columns = ["text", "emotion"]


test_data = pd.read_csv(
    "dataset/test.txt",
    sep=";",
    header=None
)

test_data.columns = ["text", "emotion"]


val_data = pd.read_csv(
    "dataset/val.txt",
    sep=";",
    header=None
)

val_data.columns = ["text", "emotion"]


print("Training data:", train_data.shape)
print("Testing data:", test_data.shape)
print("Validation data:", val_data.shape)


# ============================================================
# 2. CREATE TOKENIZER
# ============================================================
#
# Neural networks cannot directly understand words.
# Tokenization converts words into numbers so that the
# LSTM can process the sentences.
#
# ============================================================

VOCAB_SIZE = 10000
MAX_LENGTH = 50


tokenizer = tf.keras.preprocessing.text.Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>"
)


# Learn the word-to-number mapping from training sentences.
tokenizer.fit_on_texts(
    train_data["text"]
)


# ============================================================
# 3. CONVERT TEXT INTO NUMBERS
# ============================================================
#
# Each sentence is converted into a sequence of numbers.
#
# Example:
# "I am happy"
#      ↓
# [4, 13, 25]
#
# ============================================================

train_sequences = tokenizer.texts_to_sequences(
    train_data["text"]
)

val_sequences = tokenizer.texts_to_sequences(
    val_data["text"]
)

test_sequences = tokenizer.texts_to_sequences(
    test_data["text"]
)


# ============================================================
# 4. PADDING
# ============================================================
#
# Sentences have different lengths.
# Padding makes every sentence the same length so that
# the LSTM receives input with a consistent shape.
#
# ============================================================

train_padded = tf.keras.preprocessing.sequence.pad_sequences(
    train_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


val_padded = tf.keras.preprocessing.sequence.pad_sequences(
    val_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


test_padded = tf.keras.preprocessing.sequence.pad_sequences(
    test_sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)


print("\nTraining padded shape:")
print(train_padded.shape)

print("\nValidation padded shape:")
print(val_padded.shape)

print("\nTesting padded shape:")
print(test_padded.shape)


# ============================================================
# 5. CONVERT EMOTIONS INTO NUMBERS
# ============================================================
#
# The target emotions are text such as "joy" and "anger".
# We convert them into numbers because the model needs
# numerical labels during training.
#
# ============================================================

emotion_classes = sorted(
    train_data["emotion"].unique()
)


emotion_to_number = {
    emotion: number
    for number, emotion in enumerate(emotion_classes)
}


print("\nEmotion Mapping:")
print(emotion_to_number)


train_labels = train_data["emotion"].map(
    emotion_to_number
).values


val_labels = val_data["emotion"].map(
    emotion_to_number
).values


test_labels = test_data["emotion"].map(
    emotion_to_number
).values


# ============================================================
# 6. BUILD LSTM MODEL
# ============================================================
#
# Model flow:
#
# Text Numbers
#      ↓
# Embedding
#      ↓
# LSTM
#      ↓
# Dropout
#      ↓
# Dense + Softmax
#      ↓
# Emotion
#
# ============================================================

NUM_CLASSES = len(emotion_classes)


model = tf.keras.Sequential([


    # --------------------------------------------------------
    # EMBEDDING
    # --------------------------------------------------------
    #
    # Converts word IDs into meaningful numerical vectors.
    # These vectors are learned during model training.
    #
    tf.keras.layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=128,
        input_length=MAX_LENGTH
    ),


    # --------------------------------------------------------
    # LSTM
    # --------------------------------------------------------
    #
    # LSTM is the RNN component of our project.
    # It processes the words in sequence and learns
    # relationships between them.
    #
    tf.keras.layers.LSTM(128),


    # --------------------------------------------------------
    # DROPOUT
    # --------------------------------------------------------
    #
    # Randomly drops some connections during training.
    # This helps reduce overfitting.
    #
    tf.keras.layers.Dropout(0.5),


    # --------------------------------------------------------
    # OUTPUT LAYER
    # --------------------------------------------------------
    #
    # We have 6 emotion classes, so we need 6 outputs.
    # Softmax converts these outputs into probabilities.
    #
    tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# 7. DISPLAY MODEL
# ============================================================
#
# Displays the layers, output shapes and number of
# trainable parameters in our neural network.
#
# ============================================================

print("\nModel Summary:")

model.summary()


# ============================================================
# 8. COMPILE MODEL
# ============================================================
#
# Before training, we specify:
#
# Optimizer → how weights are updated
# Loss      → how prediction error is measured
# Accuracy  → how many predictions are correct
#
# ============================================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# 9. TRAIN MODEL
# ============================================================
#
# The model learns from training sentences and their
# correct emotions. Validation data is used to check
# performance while the model is learning.
#
# ============================================================

print("\nStarting Training...\n")


history = model.fit(

    train_padded,

    train_labels,

    validation_data=(
        val_padded,
        val_labels
    ),

    epochs=10,

    batch_size=32
)


# ============================================================
# 10. EVALUATE MODEL
# ============================================================
#
# After training, we test the model using unseen test data.
# This gives us the final loss and accuracy of the model.
#
# ============================================================

print("\nEvaluating Model...\n")


test_loss, test_accuracy = model.evaluate(
    test_padded,
    test_labels
)


print("\nTest Loss:")
print(test_loss)


print("\nTest Accuracy:")
print(test_accuracy)


# ============================================================
# 11. SAVE TRAINED MODEL
# ============================================================
#
# We save the trained LSTM so that we don't need to train
# it again whenever we start our Flask application.
#
# ============================================================

model.save(
    "emotion_lstm_model.keras"
)


print("\nModel saved as:")
print("emotion_lstm_model.keras")


# ============================================================
# 12. SAVE TOKENIZER
# ============================================================
#
# Flask needs the same tokenizer used during training.
# Otherwise, the word-to-number mapping may be different.
#
# ============================================================

with open(
    "tokenizer.pkl",
    "wb"
) as file:

    pickle.dump(
        tokenizer,
        file
    )


print("\nTokenizer saved as:")
print("tokenizer.pkl")


# ============================================================
# 13. SAVE EMOTION MAPPING
# ============================================================
#
# The model predicts an emotion number.
# This mapping lets Flask convert that number back into
# the actual emotion name.
#
# ============================================================

with open(
    "emotion_mapping.pkl",
    "wb"
) as file:

    pickle.dump(
        emotion_to_number,
        file
    )


print("\nEmotion mapping saved as:")
print("emotion_mapping.pkl")


# ============================================================
# 14. FINAL INFORMATION
# ============================================================

print("\n========================================")
print("TRAINING COMPLETED")
print("========================================")


print("\nEmotion Classes:")
print(emotion_classes)


print("\nFinal Test Accuracy:")
print(test_accuracy)
