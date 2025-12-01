from flask import Flask, render_template, request, send_file
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io

app = Flask(__name__)

df = pd.read_csv("disease.csv")

scaler = pickle.load(open("models/scaler.pkl", "rb"))
rf_model = pickle.load(open("models/RandomForest.pkl", "rb"))
lr_model = pickle.load(open("models/LogisticRegression.pkl", "rb"))
svm_model = pickle.load(open("models/SVM.pkl", "rb"))

accuracies = {
    "RandomForest": rf_model.score(df.drop("disease", axis=1), df["disease"]),
    "LogisticRegression": lr_model.score(scaler.transform(df.drop("disease", axis=1)), df["disease"]),
    "SVM": svm_model.score(scaler.transform(df.drop("disease", axis=1)), df["disease"])
}

def ensemble_predict(input_data):
    input_scaled = scaler.transform([input_data])
    pred_rf = rf_model.predict([input_data])[0]
    pred_lr = lr_model.predict(input_scaled)[0]
    pred_svm = svm_model.predict(input_scaled)[0]
    votes = [pred_rf, pred_lr, pred_svm]
    return max(set(votes), key=votes.count)

@app.route("/graph")
def disease_graph():
    plt.figure(figsize=(6,4))  
    
    df['disease'] = df['disease'].astype(str)
    disease_order = sorted(df['disease'].unique())
    
    sns.countplot(
        y="disease",
        data=df,
        order=disease_order,
        color='skyblue'
    )
    plt.title("Disease Distribution")
    
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    
    return send_file(buf, mimetype='image/png')


@app.route("/accuracy-graph")
def accuracy_graph():
    plt.figure(figsize=(6,4))
    models = list(accuracies.keys())
    values = list(accuracies.values())
    sns.barplot(x=models, y=values, color='lightgreen')
    plt.ylim(0,1)
    plt.ylabel("Accuracy")
    plt.title("Model Accuracies")
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    return send_file(buf, mimetype='image/png')


@app.route("/", methods=["GET","POST"])
def index():
    prediction = None
    if request.method=="POST":
        symptoms_text = request.form.get("symptoms_text", "").lower()
        input_data = [1 if col.lower() in symptoms_text else 0 for col in df.columns[:-1]]
        prediction = ensemble_predict(input_data)

    return render_template("index.html", prediction=prediction)

if __name__=="__main__":
    app.run(debug=True)
