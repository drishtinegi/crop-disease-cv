# AI-Based Crop Disease Identification Using Deep Learning

This project uses Deep Learning (Transfer Learning with Pre-trained models like ResNet) to identify disease in crops based on images of their leaves. 

## Features
- **Transfer Learning Model**: Leverages `torchvision` models for state-of-the-art accuracy.
- **Deep Learning Framework**: Built with PyTorch.
- **Streamlit Web Application**: An intuitive UI to upload images and instantly get a prediction.
- **Data Augmentation**: Incorporates typical CV augmentations (rotations, flips, color jitter) to improve model robustness.

## Setup Instructions

1.  **Clone or Navigate to the Repository**
2.  **Create a Virtual Environment (Optional but recommended)**
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
3.  **Install Requirements**
    Ensure you have [PyTorch installed with CUDA support](https://pytorch.org/get-started/locally/) if you have a GPU. Then run:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Download and Prepare Data**
    Run the data setup script. This will download a dataset via kagglehub and prepare PyTorch DataLoaders.
    ```bash
    python src/data_setup.py
    ```

2.  **Train the Model**
    ```bash
    python src/train.py
    ```
    This script saves the best model weights dynamically based on validation loss, placing `.pth` files in the `models/` directory.

3.  **Evaluate the Model**
    ```bash
    python src/evaluate.py
    ```
    View classification reports (Accuracy, F1-Score, etc.) and confusion matrices.

4.  **Run the Web UI**
    ```bash
    streamlit run app.py
    ```
    Upload sample images through the browser to test the model dynamically.
