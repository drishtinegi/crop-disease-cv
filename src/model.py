import torch
from torch import nn
import torchvision.models as models

def create_resnet50_model(num_classes: int, freeze_base: bool = True) -> nn.Module:
    """
    Creates a pre-trained ResNet50 model and modifies the classification head.
    
    Args:
        num_classes (int): The number of outputs for the final layer.
        freeze_base (bool): Whether to freeze the pre-trained weights.
        
    Returns:
        nn.Module: PyTorch model.
    """
    # Load pre-trained ResNet50
    # using weights='DEFAULT' is the modern equivalent to pretrained=True
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    
    # Freeze the base model layers if specified
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False
            
    # Modify the final classification head
    # ResNet50's final layer is named 'fc'
    in_features = model.fc.in_features
    # We create a new fully connected layer. 
    # By default, requires_grad = True for new layers
    model.fc = nn.Linear(in_features=in_features, out_features=num_classes)
    
    return model

def create_efficientnet_b0_model(num_classes: int, freeze_base: bool = True) -> nn.Module:
    """
    Creates a pre-trained EfficientNet-B0 model and modifies the classification head.
    
    Args:
        num_classes (int): The number of outputs for the final layer.
        freeze_base (bool): Whether to freeze the pre-trained weights.
        
    Returns:
        nn.Module: PyTorch model.
    """
    # Load pre-trained EfficientNet-B0
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)
    
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False
            
    # Modify the classification head
    # EfficientNet's classifier is a Sequential block, we replace the final Linear layer
    # Its structure: (0): Dropout(p=... , inplace=True)
    #                (1): Linear(in_features=1280, out_features=1000, bias=True)
    # We'll just replace the whole classifier or the linear layer
    
    # Get the in_features of the last linear layer
    in_features = model.classifier[1].in_features
    
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )
    
    return model

if __name__ == "__main__":
    # Test model creation
    model = create_resnet50_model(num_classes=10)
    print("ResNet50 created successfully.")
    print("Output layer features:", model.fc.out_features)
    
    model2 = create_efficientnet_b0_model(num_classes=10)
    print("EfficientNet-B0 created successfully.")
    print("Output layer features:", model2.classifier[1].out_features)
