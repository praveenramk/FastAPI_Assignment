# Iris SVM Classifier API

This project provides a FastAPI-based web service for predicting Iris flower species using a pre-trained Support Vector Machine (SVM) model. The model is built using scikit-learn's `SVC` classifier.

## Project Structure

- `src/`: Source code for training, prediction, and API.
  - `train.py`: Trains the SVM model on the Iris dataset and saves it as `model/svm_iris_model.pkl`.
  - `predict.py`: Loads the trained model and predicts the class for input features.
  - `main.py`: FastAPI application exposing endpoints for health check and prediction.
- `model/`: Stores the trained model file.
- `requirements.txt`: Python dependencies.
- `.gitignore`: Files and folders to ignore in version control.

## Setup

1. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

2. **Train the model:**
   ```sh
   python src/train.py
   ```
   This will create [`model/svm_iris_model.pkl`](model/svm_iris_model.pkl ).

3. **Run the API server:**
   ```sh
   uvicorn src.main:app --reload
   ```

## API Endpoints

- **Health Check**
  - `GET /`
  - Response: `{ "status": "healthy" }`

- **Predict Iris Species**
  - `POST /predict`
  - Request Body:
    ```json
    {
      "sepal_length": 5.1,
      "sepal_width": 3.5,
      "petal_length": 1.4,
      "petal_width": 0.2
    }
    ```
  - Response:
    ```json
    {
      "response": 0
    }
    ```
    The response is an integer class label (0, 1, or 2).

## Notes

- The model is trained on the classic Iris dataset using scikit-learn's SVM (`SVC` classifier).
- The API expects feature values in the same order as the dataset: sepal_length, sepal_width, petal_length, petal_width.

## License

MIT License
