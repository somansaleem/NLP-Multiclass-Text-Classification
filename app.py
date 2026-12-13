import joblib
import pandas as pd
import streamlit as st
from preprocess import clean_text

st.set_page_config(page_title="Cuisine Classifier", page_icon="🍽️", layout="centered")

@st.cache_resource
def load_artifacts():
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")

EXAMPLES = {
    "Italian-style": "spaghetti, tomatoes, basil, parmesan cheese, olive oil, garlic",
    "Mexican-style": "tortillas, black beans, jalapeno, cilantro, lime juice, cumin, avocado",
    "Indian-style": "basmati rice, garam masala, turmeric, ginger, yogurt, chickpeas",
}

if "ingredients" not in st.session_state:
    st.session_state.ingredients = ""

def set_example(text): st.session_state.ingredients = text
def clear_input(): st.session_state.ingredients = ""

st.title("🍽️ Cuisine Classifier")
st.write("Enter a recipe's ingredients and the model predicts which of **20 world cuisines** it belongs to. "
         "Built with TF-IDF features and a calibrated Linear SVM (multi-class NLP classification).")

with st.sidebar:
    st.header("About")
    st.write("Trained on 10,000 recipes (80/20 train-test split). Probabilities come from a "
             "calibrated model (`CalibratedClassifierCV`), not raw decision scores.")
    st.subheader("Try an example")
    for name, txt in EXAMPLES.items():
        st.button(name, on_click=set_example, args=(txt,), width="stretch")

st.text_area("Ingredients (separate with commas)", key="ingredients", height=140,
             placeholder="e.g. soy sauce, ginger, garlic, sesame oil, rice vinegar, scallions")
c1, c2 = st.columns(2)
predict = c1.button("Predict", type="primary", width="stretch")
c2.button("Clear", on_click=clear_input, width="stretch")

if predict:
    raw = st.session_state.ingredients
    cleaned = clean_text(raw)
    if not cleaned:
        st.warning("Please enter some ingredients first.")
    else:
        try:
            model, vec = load_artifacts()
            X = vec.transform([cleaned])
            if X.nnz == 0:
                st.warning("None of these words were seen during training, so I can't make a reliable prediction. "
                           "Try common ingredient names in English.")
            else:
                proba = model.predict_proba(X)[0]
                scores = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
                st.success(f"Predicted cuisine: **{scores.index[0].replace('_', ' ').title()}**")
                st.metric("Confidence", f"{scores.iloc[0] * 100:.1f}%")
                top = scores.head(5)
                st.subheader("Top 5 cuisines")
                st.bar_chart(top.rename(lambda s: s.replace("_", " ").title()))
                with st.expander("All class probabilities"):
                    st.dataframe(scores.mul(100).round(2).rename("Probability (%)")
                                 .rename(lambda s: s.replace("_", " ").title()), width="stretch")
        except Exception as e:
            st.error(f"Something went wrong while predicting: {e}")
