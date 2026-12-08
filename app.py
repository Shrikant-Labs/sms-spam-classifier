import os
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_nlp_resources():
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    return PorterStemmer(), set(stopwords.words('english'))

@st.cache_resource
def load_artifacts():
    with open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb') as f:
        tfidf = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    return tfidf, model

ps, STOPWORDS = load_nlp_resources()
tfidf, model = load_artifacts()

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    y = [
        ps.stem(token)
        for token in tokens
        if token.isalnum() and token not in STOPWORDS and token not in string.punctuation
    ]
    return " ".join(y)

st.title('Email/SMS Classifier')
input_sms = st.text_area('Enter the message')

if st.button('Predict'):
    if not input_sms.strip():
        st.warning('Please enter a message first.')
    else:
        transformed_text = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_text]).toarray()
        result = model.predict(vector_input)

        if result[0] == 1:
            st.header('Spam 🚨')
        else:
            st.header('Not Spam ✅')