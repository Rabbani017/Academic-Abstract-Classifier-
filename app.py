from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("model.joblib")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    abstract = request.form["abstract"]
    prediction = model.predict([abstract])[0]
    return render_template("index.html", prediction=prediction, abstract=abstract)

if __name__ == "__main__":
    app.run(debug=True)
