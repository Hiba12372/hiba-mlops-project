import pytest
import numpy as np
import pandas as pd
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, load_model


def test_prepare_data_normal(tmp_path):
    data = pd.DataFrame({
        'Surname': ['A', 'B', 'C', 'D', 'E', 'F'],
        'Geography': ['France'] * 6,
        'Gender': ['Male', 'Female'] * 3,
        'CreditScore': [600, 650, 700, 550, 720, 680],
        'Age': [30, 40, 35, 45, 28, 50],
        'Tenure': [3, 5, 2, 7, 4, 6],
        'Balance': [1000, 2000, 1500, 3000, 2500, 1200],
        'NumOfProducts': [1, 2, 1, 2, 1, 2],
        'HasCrCard': [1, 1, 0, 1, 0, 1],
        'IsActiveMember': [1, 0, 1, 0, 1, 0],
        'EstimatedSalary': [40000, 50000, 45000, 60000, 35000, 55000],
        'Exited': [0, 1, 0, 1, 0, 1],
        'RowNumber': [1, 2, 3, 4, 5, 6],
        'CustomerId': [100, 101, 102, 103, 104, 105]
    })

    csv_file = tmp_path / "test.csv"
    data.to_csv(csv_file, index=False)

    x_train, x_test, y_train, y_test = prepare_data(str(csv_file))

    assert len(x_train) == 4
    assert len(x_test) == 2
    assert len(y_train) == 4
    assert len(y_test) == 2


def test_prepare_data_file_missing(tmp_path):
    missing_file = tmp_path / "inexistant.csv"

    with pytest.raises(FileNotFoundError):
        prepare_data(str(missing_file))
def test_train_model_normal():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    assert model is not None
    assert len(model.predict(x_train)) == 4


def test_train_model_empty_data():
    x_train = np.empty((0, 2))
    y_train = np.array([])

    with pytest.raises(ValueError):
        train_model(x_train, y_train)
def test_evaluate_model_normal():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    x_test = np.array([[1, 2], [4, 5]])
    y_test = np.array([0, 1])

    accuracy = evaluate_model(model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_evaluate_model_invalid_data():
    x_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    x_test = np.array([[1, 2], [4, 5]])
    y_test = np.array([0])

    with pytest.raises(ValueError):
        evaluate_model(model, x_test, y_test)
def test_save_model_normal(tmp_path):
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    model_path = tmp_path / "model.joblib"

    save_model(model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path():
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    with pytest.raises((FileNotFoundError, OSError)):
        save_model(model, "/chemin/inexistant/model.joblib")
def test_load_model_normal(tmp_path):
    x_train = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_train = np.array([0, 1, 0, 1])

    model = train_model(x_train, y_train)

    model_path = tmp_path / "model.joblib"

    save_model(model, str(model_path))

    loaded_model = load_model(str(model_path))

    assert loaded_model is not None
    assert len(loaded_model.predict(x_train)) == 4


def test_load_model_file_missing(tmp_path):
    missing_file = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError):
        load_model(str(missing_file))
