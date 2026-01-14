# IMDB Sentiment Analysis with SimpleRNN

A Deep Learning project that classifies movie reviews from the IMDB dataset as either **Positive** or **Negative**. This project utilizes a Recurrent Neural Network (SimpleRNN) to process sequential text data, demonstrating fundamental concepts in Natural Language Processing (NLP).

## 📌 Project Overview
The goal of this project is to build a binary classification model capable of understanding the sentiment of text. It uses the Keras `imdb` dataset, restricting the vocabulary to the top 1,000 most frequent words for efficiency.

**Key Workflows:**
1.  **Data Loading:** Merging train/test splits to create a custom 80/20 split.
2.  **Preprocessing:** Padding sequences to a fixed length of 200 to ensure uniform input for the RNN.
3.  **Modeling:** Using an Embedding layer followed by a SimpleRNN layer.
4.  **Training:** Implementing Early Stopping to prevent overfitting.
5.  **Visualization:** Plotting training history (Accuracy vs. Loss).

## 🛠️ Tech Stack

* **Language:** Python 3.11.14
* **Deep Learning Framework:** TensorFlow / Keras
* **Data Manipulation:** NumPy
* **Visualization:** Matplotlib

## ⚙️ Model Architecture

The model is built using the Keras `Sequential` API:

| Layer Type | Parameters | Description |
| :--- | :--- | :--- |
| **Embedding** | `input_dim=1000`, `output_dim=32` | Converts integer-encoded words into dense vectors of fixed size. |
| **SimpleRNN** | `units=128`, `activation='tanh'` | Processes the sequence data, capturing temporal dependencies. |
| **Dense** | `units=1`, `activation='sigmoid'` | Output layer that outputs a probability (0 to 1) for binary classification. |

## 🚀 How to Run

1.  **Install Dependencies:**
    Ensure you have the required libraries installed.
    ```bash
    pip install tensorflow numpy matplotlib
    ```

2.  **Run the Script:**
    Execute the Python script to train the model and visualize results.
    ```bash
    python main.py
    ```

## 📊 Results & Visualization

Upon running the script, the model trains for up to 10 epochs (or fewer if Early Stopping triggers). Two plots will be generated:
* **Accuracy Plot:** Compares Training vs. Validation Accuracy.
* **Loss Plot:** Compares Training vs. Validation Loss.

The final model is saved as `simple_rnn_imdb.h5` for future inference.

## 🧪 Sample Inference
The script includes a demonstration of how to load the saved model and predict the sentiment of a single review sample.

* **Score > 0.5:** Positive Sentiment
* **Score < 0.5:** Negative Sentiment

## 📜 License
This project is open-source and available for educational purposes.