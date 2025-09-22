from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import joblib


def fit_model(X_train, y_train):
    """
    Train a Support Vector Machine Classifier and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    """
    svm_classifier = SVC(kernel="rbf", gamma=0.05, C=10)
    svm_classifier.fit(X_train, y_train)
    joblib.dump(svm_classifier, "/mnt/d/MLOps_Assignments/Assignment_1_FastAPI/model/svm_iris_model.pkl")

if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
    fit_model(X_train, y_train)