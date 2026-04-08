import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np

from model import create_efficientnet_b0_model, create_resnet50_model
from data_setup import download_and_extract_data

def evaluate_model():
    data_dir = "data"
    models_dir = "models"
    model_name = "efficientnet" # MUST match what was trained
    batch_size = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load class names
    classes_path = os.path.join(models_dir, 'classes.json')
    if not os.path.exists(classes_path):
        print("classes.json not found. Run train.py first.")
        return
        
    with open(classes_path, 'r') as f:
        class_names = json.load(f)
    num_classes = len(class_names)

    # 2. Get data (Assuming it's already downloaded by train.py)
    def find_classes_dir(directory):
        for root, dirs, files in os.walk(directory):
            if len(dirs) > 5:
                return root
        return directory

    # The new clean dataset path
    dest_dir = os.path.join(data_dir, "Full_PlantVillage")
    actual_data_dir = dest_dir 
    print(f"Loading data from {actual_data_dir}")

    # We only need validation dataset to test (if no separate test set exists)
    # Using the same transform for validation
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # Ideally should evaluate on a held-out test set. We'll load the full dataset 
    # but practically we would use the specific validation split indices from train.py
    # For a quick evaluation, if the train split isn't saved, this tests on the whole set
    dataset = datasets.ImageFolder(root=actual_data_dir, transform=val_transform)

    # --- SPEED OPTIMIZATION FOR EVALUATION ---
    # Take only a small subset (e.g., 500 images) so this finishes in ~1 minute on CPU
    indices = torch.randperm(len(dataset))[:500] 
    dataset = torch.utils.data.Subset(dataset, indices)
    print(f"*** FAST EVALUATION: Testing on 500 random images for quick results ***")

    test_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 3. Load Model
    model_path = os.path.join(models_dir, f'best_{model_name}.pth')
    if not os.path.exists(model_path):
        print(f"Model weights not found at {model_path}. Run train.py first.")
        return

    if model_name == "efficientnet":
        model = create_efficientnet_b0_model(num_classes=num_classes, freeze_base=False)
    else:
        model = create_resnet50_model(num_classes=num_classes, freeze_base=False)
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 4. Predictions
    all_preds = []
    all_labels = []

    print("Running Inference...")
    with torch.no_grad():
        for inputs, labels in test_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. Metrics
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 6. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(15, 12)) # Large figure for many classes
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as confusion_matrix.png")

if __name__ == "__main__":
    evaluate_model()
