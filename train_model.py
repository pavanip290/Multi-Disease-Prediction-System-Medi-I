import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle
import os

if not os.path.exists("models"):
    os.makedirs("models")

df = pd.read_csv("disease.csv")     

# Features and Target
X = df.drop("disease", axis=1)
y = df["disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pickle.dump(scaler, open("models/scaler.pkl", "wb"))

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "SVM": SVC(probability=True)
}

accuracies = {}

for name, model in models.items():
    if name == "RandomForest":
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, preds)
    accuracies[name] = acc

    pickle.dump(model, open(f"models/{name}.pkl", "wb"))

print("\n=== MODEL ACCURACIES ===")
for m, a in accuracies.items():
    print(f"{m}: {a:.4f}")

def ensemble_predict(input_data):
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
    rf = pickle.load(open("models/RandomForest.pkl", "rb"))
    lr = pickle.load(open("models/LogisticRegression.pkl", "rb"))
    svm = pickle.load(open("models/SVM.pkl", "rb"))

    input_scaled = scaler.transform([input_data])

    pred_rf = rf.predict([input_data])[0]
    pred_lr = lr.predict(input_scaled)[0]
    pred_svm = svm.predict(input_scaled)[0]

    votes = [pred_rf, pred_lr, pred_svm]
    final = max(set(votes), key=votes.count)
    return final


print("\nTraining completed! Models saved in /models folder.")
