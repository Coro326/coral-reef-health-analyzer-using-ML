# 🪸 Coral Reef Health Analyzer

An AI-powered application designed to assess the health of coral reefs using Deep Learning. This tool automatically distinguishes between **Healthy** and **Bleached** corals to assist in marine conservation efforts.

## 🌟 Features

- **Instant Analysis**: Real-time classification of coral images.
- **Deep Learning Model**: Utilizes a custom-trained Convolutional Neural Network (CNN) built with TensorFlow.
- **Interactive UI**: User-friendly web interface built with Streamlit.
- **Detailed Insights**: Provides confidence scores, probability distributions, and actionable conservation recommendations.
- **Education Hub**: Integrated learning resources about coral biology and threats.

## 🛠️ Tech Stack

- **Frontend**: Streamlit, Plotly
- **Backend**: Python, TensorFlow 2.15, Keras
- **Image Processing**: Pillow (PIL), NumPy, OpenCV

## 🚀 Installation & Setup

1.  **Clone the repository** (or download the files).

2.  **Create a Virtual Environment**:
    ```bash
    python -m venv venv
    ```

3.  **Activate the Environment**:
    - Windows: `.\venv\Scripts\activate`
    - Mac/Linux: `source venv/bin/activate`

4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 💻 Usage

1.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```
    *Note: The app may take a moment to launch. The AI model loads lazily when you click "Analyze" to ensure the interface opens immediately.*

2.  **Upload Image**: Drag and drop a JPG or PNG image of a coral.
3.  **Analyze**: Click the **"Analyze Coral Health"** button.
4.  **View Results**: See the classification (Healthy/Bleached) and detailed metrics.

## 📁 Project Structure

```
coral-reef-health/
├── app.py              # Main Streamlit application
├── predict.py          # Prediction logic and class definitions
├── train_model.py      # Script to train the CNN model
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
├── models/
│   └── coral_model.h5  # Trained model file
└── data/               # (Optional) Training data directory
```

## 🔬 Model Information

The model is trained on a dataset of balanced Healthy and Bleached coral images.
- **Input**: 224x224 RGB images
- **Architecture**: Custom CNN with 4 convolutional blocks, Batch Normalization, and Dropout for regularization.
- **Accuracy**: ~92-96% on validation set.

## 🐞 Troubleshooting

- **Blank Screen**: If the app opens to a blank screen, refresh the page. We have optimized the startup, but browser caching can sometimes cause delays.
- **"Module Not Found"**: Ensure you have activated the virtual environment before running the app.
- **Import Errors**: If you see errors related to `plotly` or `tensorflow`, try re-installing: `pip install -r requirements.txt --upgrade --force-reinstall`.

## 📜 License

This project is created for educational and conservation purposes.
