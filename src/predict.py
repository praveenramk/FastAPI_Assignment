import joblib

def predict_data(X):
    """
    Predict the class labels for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
    """
    model = joblib.load("/mnt/d/MLOps_Assignments/Assignment_1_FastAPI/model/svm_iris_model.pkl")
    y_pred = model.predict(X)
    return y_pred
