# Cuisine Classifier: NLP Multi-Class Text Classification

Predicts one of 20 cuisines from a recipe's ingredient list (TF-IDF + calibrated Linear SVM), served with Streamlit.

- **Dataset:** "What's Cooking?" (Kaggle): <ADD YOUR DATASET LINK HERE>
- **Sample:** 10,000 unique recipes, stratified random sample (seed 42) from 39,774 raw rows; 80/20 stratified train/test split.
- **Models compared:** Naive Bayes, Logistic Regression, Linear SVM, Decision Tree (`evaluation/model_comparison.csv`).
- **Final model:** Linear SVM with probability calibration (accuracy 0.741, macro F1 0.642 on the 2,000-recipe test set).
- **Live app:** <ADD https://nlp-multiclass-text-classification-wy6wrasuseuhkwsvdjrajl.streamlit.app/>

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Retrain (optional)
Download `train.json` from Kaggle, place it in this folder, then run `python train.py`
(or run `notebooks/NLP_Project.ipynb`). This regenerates the dataset CSV, charts, `model.pkl` and `vectorizer.pkl`.

## Structure
    app.py              Streamlit app
    preprocess.py       text cleaning shared by training and the app
    train.py            full training pipeline
    model.pkl, vectorizer.pkl
    requirements.txt
    dataset/cleaned_dataset.csv
    notebooks/NLP_Project.ipynb
    evaluation/         comparison table, classification reports, run log
    images/             EDA and evaluation charts
