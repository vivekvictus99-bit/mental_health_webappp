from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model/mental_health_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    sleep = float(request.form["sleep"])
    work_stress = int(request.form["work_stress"])
    social_support = int(request.form["social_support"])
    family_history = int(request.form["family_history"])

    data = np.array([[sleep, work_stress, social_support, family_history]])
    prediction = model.predict(data)[0]

    if prediction == 0:
        result = "Mentally Healthy 😊"
        color = "green"
    elif prediction == 1:
        result = "Under Stress ⚠️"
        color = "orange"
    else:
        result = "At Risk of Depression/Anxiety 🚨"
        color = "red"

    return render_template("result.html", result=result, color=color)

if __name__ == "__main__":
    app.run(debug=True)
