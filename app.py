# app.py - Gradio demo for the Iris classification project
# Three tabs: explore the data, train the model, evaluate / predict.

import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw plots without a screen
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr

from sklearn.metrics import confusion_matrix

from src.dataset import Dataset
from src.model import Model


# ---------- Tab 1: explore the data ----------
def show_data():
    data = Dataset().load(save_raw=False)
    df = data.frame

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df, x="petal length (cm)", y="petal width (cm)",
                    hue="species_name", ax=ax)
    ax.set_title("Iris: petal length vs petal width")

    return df.head(10), fig


# ---------- Tab 2: train the model ----------
def train_model(test_size, max_iter):
    data = Dataset(test_size=test_size, random_state=42).prepare(save=False)
    model = Model(max_iter=int(max_iter), random_state=42)
    model.fit(data.X_train, data.y_train)

    train_acc = model.score(data.X_train, data.y_train)
    test_acc = model.score(data.X_test, data.y_test)

    return f"Train accuracy: {train_acc:.2%}\nTest accuracy: {test_acc:.2%}"


# ---------- Tab 3: evaluate + predict ----------
def evaluate_model():
    data = Dataset(random_state=42).prepare(save=False)
    model = Model().fit(data.X_train, data.y_train)

    y_pred = model.predict(data.X_test)
    cm = confusion_matrix(data.y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=data.target_names,
                yticklabels=data.target_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")

    acc = model.score(data.X_test, data.y_test)
    return f"Test accuracy: {acc:.2%}", fig


def predict_flower(sl, sw, pl, pw):
    data = Dataset(random_state=42).prepare(save=False)
    model = Model().fit(data.X_train, data.y_train)

    x = np.array([[sl, sw, pl, pw]])
    pred = model.predict(x)[0]
    return f"Predicted species: {data.target_names[pred]}"


# ---------- build the interface ----------
with gr.Blocks() as demo:
    gr.Markdown("# Iris Flower Classification Demo")

    with gr.Tab("1. Explore data"):
        gr.Markdown("See the first rows of the dataset and a scatter plot.")
        show_btn = gr.Button("Show data")
        data_table = gr.Dataframe()
        data_plot = gr.Plot()
        show_btn.click(show_data, outputs=[data_table, data_plot])

    with gr.Tab("2. Train"):
        gr.Markdown("Pick the settings and train the model.")
        test_size = gr.Slider(0.1, 0.5, value=0.2, step=0.05, label="Test size")
        max_iter = gr.Slider(50, 500, value=200, step=50, label="Max iterations")
        train_btn = gr.Button("Train")
        train_out = gr.Textbox(label="Result")
        train_btn.click(train_model, inputs=[test_size, max_iter], outputs=train_out)

    with gr.Tab("3. Evaluate & predict"):
        gr.Markdown("Evaluate on the test set, or predict a single flower.")
        eval_btn = gr.Button("Evaluate on test set")
        eval_out = gr.Textbox(label="Accuracy")
        eval_plot = gr.Plot()
        eval_btn.click(evaluate_model, outputs=[eval_out, eval_plot])

        gr.Markdown("### Predict one flower (measurements in cm)")
        sl = gr.Number(value=5.1, label="Sepal length")
        sw = gr.Number(value=3.5, label="Sepal width")
        pl = gr.Number(value=1.4, label="Petal length")
        pw = gr.Number(value=0.2, label="Petal width")
        pred_btn = gr.Button("Predict")
        pred_out = gr.Textbox(label="Prediction")
        pred_btn.click(predict_flower, inputs=[sl, sw, pl, pw], outputs=pred_out)


if __name__ == "__main__":
    demo.launch()
