import os
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB
import warnings

# Import the custom Mixed Naive Bayes model
from naive_bayes import MixedNaiveBayesScratch

warnings.filterwarnings("ignore")

def load_data():
    DATA_URL = ("https://raw.githubusercontent.com/dsrscientist/"
                "dataset1/master/heart.csv")
    DATA_PATH = "heart_disease.csv"

    if not os.path.exists(DATA_PATH):
        print("Downloading heart.csv …")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    rename_map = {
        "HeartDisease": "target",
        "MaxHR": "thalach",
        "Cholesterol": "chol",
        "Age": "age",
        "Sex": "sex",
        "ChestPainType": "cp",
        "FastingBS": "fbs",
        "RestingECG": "restecg",
        "ExerciseAngina": "exang",
        "Oldpeak": "oldpeak",
        "ST_Slope": "slope",
    }
    df.rename(columns=rename_map, inplace=True)

    for col in ["sex", "cp", "exang"]:
        if df[col].dtype == object:
            df[col] = df[col].astype("category").cat.codes

    FEATURES = ["age", "sex", "cp", "chol", "thalach", "exang", "oldpeak", "ca"]
    df = df[FEATURES + ["target_binary"]].dropna()

    X = df[FEATURES].values
    y = df["target_binary"].values
    
    return X, y, FEATURES

def main():
    X, y, FEATURES = load_data()
    
    CATEGORICAL_IDX = [1, 2, 5, 7]   # sex, cp, exang, ca
    NUMERICAL_IDX   = [0, 3, 4, 6]   # age, chol, thalach, oldpeak
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("=" * 60)
    print("PART 1 — NAIVE BAYES FROM SCRATCH (Mixed: Gaussian + Categorical)")
    print("=" * 60)
    
    scratch_model = MixedNaiveBayesScratch(
        cat_idx=CATEGORICAL_IDX,
        num_idx=NUMERICAL_IDX,
        alpha=1.0
    )
    scratch_model.fit(X_train, y_train)
    y_pred_scratch = scratch_model.predict(X_test)
    
    print(f"\nAccuracy  : {accuracy_score(y_test, y_pred_scratch):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_scratch,
                                target_names=["No Disease", "Disease"]))

    print("\n" + "=" * 60)
    print("PART 2 — NAIVE BAYES USING SKLEARN (GaussianNB)")
    print("=" * 60)
    
    sklearn_model = GaussianNB()
    sklearn_model.fit(X_train, y_train)
    y_pred_sklearn = sklearn_model.predict(X_test)
    
    print(f"\nAccuracy  : {accuracy_score(y_test, y_pred_sklearn):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_sklearn,
                                target_names=["No Disease", "Disease"]))

if __name__ == "__main__":
    main()
