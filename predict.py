import joblib

def predict_abstract(text):
    model = joblib.load("model.joblib")
    prediction = model.predict([text])[0]
    return prediction

if __name__ == "__main__":
    sample = "This paper explores convolutional neural networks for image recognition."
    print("Prediction:", predict_abstract(sample))
