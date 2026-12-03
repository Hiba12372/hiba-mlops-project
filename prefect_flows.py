from prefect import task, flow

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)
@task
def prepare_task():
    print("Preparing data...")
    return prepare_data()
@task
def train_task(data):
    print("Training model...")

    x_train, x_test, y_train, y_test = data

    model = train_model(x_train, y_train)

    return model, x_test, y_test
@task
def save_task(model):
    print("Saving model...")
    save_model(model)
@task
def evaluate_task(model, x_test, y_test):
    print("Evaluating model...")
    accuracy = evaluate_model(model, x_test, y_test)
    return accuracy
@flow(name="Complete ML Pipeline")
def all():
    data = prepare_task()

    model, x_test, y_test = train_task(data)

    save_task(model)

    accuracy = evaluate_task(model, x_test, y_test)

    print(f"Pipeline completed! Accuracy: {accuracy}")

    return accuracy
@flow(name="Prepare Data Flow")
def prepare():
    data = prepare_task()
    print("Data preparation completed!")
    return data
@flow(name="Train Model Flow")
def train():
    data = prepare_task()
    model, x_test, y_test = train_task(data)
    save_task(model)
    print("Model training completed!")
    return model
@task
def load_model_task():
    print("Loading trained model...")
    return load_model()


@task
def predict_task(model, x_test):
    print("Making predictions...")
    predictions = model.predict(x_test)
    print("First 5 predictions:", predictions[:5])
    return predictions


@flow(name="Predict Flow")
def predict():
    data = prepare_task()
    x_train, x_test, y_train, y_test = data

    model = load_model_task()
    predictions = predict_task(model, x_test)

    print("Prediction completed!")
    return predictions
@flow(name="Evaluate Model Flow")
def evaluate():
    data = prepare_task()
    x_train, x_test, y_train, y_test = data

    model = load_model_task()

    accuracy = evaluate_task(model, x_test, y_test)

    print(f"Evaluation completed! Accuracy: {accuracy}")
    return accuracy
import subprocess
import sys

@task
def install_dependencies_task():
    print("Installing dependencies...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True
    )
    print("Dependencies installed successfully!")


@flow(name="Install Dependencies Flow")
def install():
    install_dependencies_task()
    print("Installation flow completed!")
import os

@task
def clean_files_task():
    files_to_delete = [
        "__pycache__",
        ".pytest_cache"
    ]

    for item in files_to_delete:
        if os.path.isdir(item):
            import shutil
            shutil.rmtree(item)
            print(f"Deleted: {item}")

    print("Temporary files cleaned!")


@flow(name="Clean Project Flow")
def clean():
    clean_files_task()
    print("Clean flow completed!")
import py_compile

@task
def check_code_task():
    python_files = [
        "main.py",
        "model_pipeline.py",
        "prefect_flows.py"
    ]

    for file in python_files:
        print(f"Checking {file}...")
        py_compile.compile(file, doraise=True)

    print("All Python files are correct!")


@flow(name="Code Check Flow")
def code():
    check_code_task()
    print("Code verification completed!")
if __name__ == "__main__":
    all()

