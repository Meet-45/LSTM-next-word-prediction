import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load saved artifacts
# -----------------------------
@st.cache_resource
def load_assets():
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    model = load_model("lstm_model.h5")
    return tokenizer, max_len, model


tokenizer, max_len, model = load_assets()

# -----------------------------
# Prediction function
# -----------------------------
def predict_next_word(text, tokenizer, max_len, model):
    seq = tokenizer.texts_to_sequences([text])[0]
    seq = pad_sequences([seq], maxlen=max_len - 1, padding="pre")

    preds = model.predict(seq, verbose=0)
    predicted_index = np.argmax(preds)

    # index -> word
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return None


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Next Word Prediction (LSTM)")
st.write("Type a sentence and the model will predict the next word.")

user_input = st.text_input("Enter text")

if st.button("Predict Next Word"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        next_word = predict_next_word(
            user_input, tokenizer, max_len, model
        )

        if next_word:
            st.success(f"**Predicted next word:** {next_word}")
        else:
            st.error("Could not predict the next word.")
