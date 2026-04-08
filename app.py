import os
import json
import torch
import streamlit as st
from PIL import Image
from torchvision import transforms
import sys
import numpy as np
import matplotlib.pyplot as plt

# Add 'src' to path so we can import model
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from model import create_efficientnet_b0_model, create_resnet50_model

# Streamlit App Configuration
st.set_page_config(page_title="Crop Disease AI Identifier", layout="wide")

# Constants
MODELS_DIR = "models"
MODEL_NAME = "efficientnet" # MUST match what was trained

@st.cache_resource
def load_model_and_classes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load class names
    classes_path = os.path.join(MODELS_DIR, 'classes.json')
    if not os.path.exists(classes_path):
        return None, None, f"Could not find {classes_path}. Please train the model first."
        
    with open(classes_path, 'r') as f:
        class_names = json.load(f)
    num_classes = len(class_names)
    
    # Load model
    model_path = os.path.join(MODELS_DIR, f'best_{MODEL_NAME}.pth')
    if not os.path.exists(model_path):
         # Create an untrained model just for rendering purposes if not trained yet
         # (Helpful for initially viewing the UI structure before training)
         st.warning("Pre-trained weights not found. Using an initialized (untrained) model for UI demonstration.")
         if MODEL_NAME == "efficientnet":
             model = create_efficientnet_b0_model(num_classes=num_classes)
         else:
             model = create_resnet50_model(num_classes=num_classes)
         model = model.to(device)
         model.eval()
         return model, class_names, None

    # Normal loading of a trained model
    if MODEL_NAME == "efficientnet":
        model = create_efficientnet_b0_model(num_classes=num_classes, freeze_base=False)
    else:
        model = create_resnet50_model(num_classes=num_classes, freeze_base=False)
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    return model, class_names, None

def transform_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0) # Add batch dimension

def get_prediction(model, image_tensor):
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
    return probabilities.cpu().numpy()

# UI Layout
st.title("🍃 AI Crop Disease Identifier")
st.write("Upload an image of a crop leaf, and the deep learning model will diagnose if it is healthy or diseased.")

model, class_names, error = load_model_and_classes()

if error:
    st.error(error)
    st.stop()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    col1, col2 = st.columns(2)
    
    image = Image.open(uploaded_file).convert('RGB')
    with col1:
        st.subheader("Uploaded Image")
        st.image(image, width='stretch')
        
    # Process image
    st.write("Processing image...")
    image_tensor = transform_image(image)
    
    # Make prediction
    probs = get_prediction(model, image_tensor)
    
    # Get Top 3 predictions
    top3_indices = np.argsort(probs)[-3:][::-1]
    
    with col2:
        st.subheader("Diagnosis Results")
        
        top_disease = class_names[top3_indices[0]]
        top_prob = probs[top3_indices[0]]
        
        if top_prob > 0.8:
             st.success(f"**High Confidence:** The model predicts **{top_disease}** with {top_prob*100:.2f}% certainty.")
        else:
             st.warning(f"**Moderate Confidence:** The model predicts **{top_disease}** with {top_prob*100:.2f}% certainty.")

        # Plot probabilities
        st.write("Top 3 Predictions:")
        top3_classes = [class_names[i] for i in top3_indices]
        top3_probs = [probs[i] for i in top3_indices]
        
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(top3_classes[::-1], top3_probs[::-1], color='skyblue')
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probability')
        st.pyplot(fig)
