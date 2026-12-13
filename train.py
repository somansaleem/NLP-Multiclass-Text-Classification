import json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from preprocess import ingredients_to_text, clean_text
warnings.filterwarnings("ignore")
SEED = 42
import os
UP = next(p for p in ["train.json", "/mnt/user-data/uploads/train.json"] if os.path.exists(p))  # put train.json next to this file
log = open("evaluation/run_log.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

# ---------- PART 1: inspection + 10,000 sample ----------
raw = pd.DataFrame(json.load(open(UP)))
P("Raw shape:", raw.shape, "| columns:", list(raw.columns))
P("Missing:", raw.isna().sum().to_dict(), "| duplicate ids:", raw.id.duplicated().sum())
df = pd.DataFrame({"text": raw.ingredients.apply(ingredients_to_text).apply(clean_text),
                   "label": raw.cuisine.astype(str).str.strip()})
n0 = len(df)
df = df[(df.text.str.len() > 0) & (df.label.str.len() > 0)]
P("Removed empty text/label:", n0 - len(df))
# texts that appear with >1 different label are ambiguous -> drop all copies
amb = df.groupby("text").label.nunique(); amb = amb[amb > 1].index
n1 = len(df); df = df[~df.text.isin(amb)]
P("Removed ambiguous (same text, different labels):", n1 - len(df))
n2 = len(df); df = df.drop_duplicates("text")
P("Removed exact duplicates:", n2 - len(df))
P("Valid unique records:", len(df))
assert len(df) >= 10000
# stratified random sample of exactly 10,000
frac = 10000 / len(df)
parts = [g.sample(frac=frac, random_state=SEED) for _, g in df.groupby("label")]
s = pd.concat(parts)
if len(s) > 10000:   # fix rounding
    s = s.sample(10000, random_state=SEED)
elif len(s) < 10000:
    rest = df.drop(s.index).sample(10000 - len(s), random_state=SEED)
    s = pd.concat([s, rest])
data = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
assert len(data) == 10000 and data.text.is_unique and data.isna().sum().sum() == 0
data.to_csv("dataset/cleaned_dataset.csv", index=False)
P("Final dataset:", data.shape, "classes:", data.label.nunique())
dist = data.label.value_counts()
P(pd.DataFrame({"count": dist, "percent": (dist / len(data) * 100).round(2)}).to_string())

# ---------- PART 2: EDA ----------
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 6)); sns.barplot(x=dist.values, y=dist.index, color="#2f6fdb")
plt.title("Class Distribution (10,000 samples)"); plt.xlabel("Number of recipes"); plt.ylabel("Cuisine")
plt.tight_layout(); plt.savefig("images/class_distribution.png", dpi=150); plt.close()
plt.figure(figsize=(10, 6)); (dist / len(data) * 100).plot.barh(color="#e07b39")
plt.title("Class Distribution (%)"); plt.xlabel("Percent of dataset"); plt.ylabel("Cuisine"); plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig("images/class_percentages.png", dpi=150); plt.close()
wc = data.text.str.split().str.len()
P("Words per recipe:", wc.describe().round(2).to_dict())
plt.figure(figsize=(8, 5)); sns.histplot(wc, bins=40, color="#2f6fdb")
plt.title("Text Length Distribution (words per recipe)"); plt.xlabel("Number of words"); plt.ylabel("Recipes")
plt.tight_layout(); plt.savefig("images/text_length.png", dpi=150); plt.close()
top = Counter(w for t in data.text for w in t.split()).most_common(20)
plt.figure(figsize=(9, 6)); sns.barplot(x=[c for _, c in top], y=[w for w, _ in top], color="#3a9d5d")
plt.title("20 Most Frequent Words"); plt.xlabel("Frequency"); plt.ylabel("Word")
plt.tight_layout(); plt.savefig("images/top_words.png", dpi=150); plt.close()
P("Top words:", top[:10])

# ---------- PART 4/5: split, TF-IDF (fit on train only), models ----------
Xtr_t, Xte_t, ytr, yte = train_test_split(data.text, data.label, test_size=0.2,
                                          stratify=data.label, random_state=SEED)
P("Train/test sizes:", len(Xtr_t), len(Xte_t))
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=20000)
Xtr = vec.fit_transform(Xtr_t); Xte = vec.transform(Xte_t)
P("TF-IDF matrix:", Xtr.shape)
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)   # tuning uses TRAIN data only
def tune(est, grid):
    g = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr)
    P(type(est).__name__, "best params:", g.best_params_, "cv macro-F1: %.4f" % g.best_score_)
    return g.best_estimator_
models = {
    "Naive Bayes": tune(MultinomialNB(), {"alpha": [0.05, 0.1, 0.3, 1.0]}),
    "Logistic Regression": tune(LogisticRegression(max_iter=2000), {"C": [1, 5, 10, 20]}),
    "Linear SVM": tune(LinearSVC(), {"C": [0.1, 0.3, 1.0]}),
    "Decision Tree": tune(DecisionTreeClassifier(random_state=SEED), {"max_depth": [30, None], "min_samples_leaf": [1, 3]}),
}
# ---------- PART 6: evaluation ----------
classes = sorted(data.label.unique()); rows = []; preds = {}
for n, m in models.items():
    p = m.fit(Xtr, ytr).predict(Xte); preds[n] = p
    pm, rm, fm, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yte, p, average="weighted", zero_division=0)
    rows.append(dict(Model=n, Accuracy=accuracy_score(yte, p), Precision_macro=pm, Recall_macro=rm, F1_macro=fm,
                     Precision_weighted=pw, Recall_weighted=rw, F1_weighted=fw))
comp = pd.DataFrame(rows).round(4); P("\n" + comp.to_string(index=False))
comp.to_csv("evaluation/model_comparison.csv", index=False)
ax = comp.set_index("Model")[["Accuracy", "F1_macro", "F1_weighted"]].plot.bar(figsize=(9, 5), rot=15)
ax.set_title("Model Comparison on Test Set"); ax.set_ylabel("Score"); ax.set_ylim(0, 1); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig("images/model_comparison.png", dpi=150); plt.close()
def cm_plot(name, p, path):
    cm = confusion_matrix(yte, p, labels=classes)
    plt.figure(figsize=(12, 10)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix - {name}"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.xticks(rotation=60, ha="right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
with open("evaluation/classification_reports.txt", "w") as f:
    for n, p in preds.items():
        f.write(f"===== {n} =====\n" + classification_report(yte, p, digits=3, zero_division=0) + "\n")
        cm_plot(n, p, f"images/confusion_matrix_{n.lower().replace(' ', '_')}.png")

# ---------- final model: choose by macro-F1 (ties -> weighted F1) ----------
best = comp.sort_values(["F1_macro", "F1_weighted"], ascending=False).iloc[0].Model
P("Best by macro-F1:", best)
final = models[best]
if best == "Linear SVM":   # LinearSVC has no real probabilities -> calibrate (train data only)
    final = CalibratedClassifierCV(LinearSVC(C=models[best].C), cv=3, method="sigmoid").fit(Xtr, ytr)
    p = final.predict(Xte)
    P("Calibrated SVM re-evaluated: acc=%.4f macroF1=%.4f" % (accuracy_score(yte, p), precision_recall_fscore_support(yte, p, average="macro")[2]))
    preds["Final (calibrated SVM)"] = p
else:
    p = preds[best]
cm_plot(best, p, "images/confusion_matrix.png")
open("evaluation/classification_report.txt", "w").write(classification_report(yte, p, digits=3, zero_division=0))
joblib.dump(final, "model.pkl"); joblib.dump(vec, "vectorizer.pkl")
P("Saved model.pkl and vectorizer.pkl;", "supports predict_proba:", hasattr(final, "predict_proba"))
