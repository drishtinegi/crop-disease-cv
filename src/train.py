import os
import time
import json
import torch
from torch import nn, optim
from tqdm import tqdm
import data_setup
from model import create_efficientnet_b0_model, create_resnet50_model

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    loop = tqdm(dataloader, desc='Training', leave=False)
    for inputs, labels in loop:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        _, preds = torch.max(outputs, 1)
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total += inputs.size(0)
        
        loop.set_postfix({'loss': loss.item()})

    epoch_loss = running_loss / total
    epoch_acc = running_corrects.double() / total
    return epoch_loss, epoch_acc.item()

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    loop = tqdm(dataloader, desc='Validation', leave=False)
    with torch.no_grad():
        for inputs, labels in loop:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_corrects.double() / total
    return epoch_loss, epoch_acc.item()

def main():
    # Configuration
    data_dir = "data"
    batch_size = 32
    num_epochs = 3 # Reduced to 3 for ultra-fast training
    learning_rate = 1e-3
    model_name = "efficientnet" # or "resnet50"
    models_dir = "models"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(models_dir, exist_ok=True)

    # 1. Download and get data
    dest_dir = data_setup.download_and_extract_data(data_dir)
    
    # The new download setup puts classes directly in 'Full_PlantVillage'
    actual_data_dir = dest_dir 
    
    # 2. Setup Checkpoint Paths (Define early to avoid UnboundLocalError)
    checkpoint_path = os.path.join(models_dir, f'checkpoint_{model_name}.pth')
    model_save_path = os.path.join(models_dir, f'best_{model_name}.pth')
    start_epoch = 0

    # Check if we need to reset because class count changed (16 -> 38)
    classes_json_path = os.path.join(models_dir, 'classes.json')
    if os.path.exists(classes_json_path):
        with open(classes_json_path, 'r') as f:
            old_classes = json.load(f)
        
        # If we are moving from 16 to 38, we MUST delete old checkpoints
        if len(old_classes) < 30: 
            print("Detected shift to full dataset. Clearing old 15-class weights to avoid errors...")
            for f_path in [checkpoint_path, model_save_path]:
                if os.path.exists(f_path): os.remove(f_path)
    
    # 3. Create dataloaders
    train_dl, val_dl, class_names = data_setup.create_dataloaders(actual_data_dir, batch_size=batch_size)
    num_classes = len(class_names)
    
    # Save class names
    with open(os.path.join(models_dir, 'classes.json'), 'w') as f:
        json.dump(class_names, f)

    # 3. Create Model
    if model_name == "efficientnet":
        model = create_efficientnet_b0_model(num_classes=num_classes, freeze_base=True)
    else:
        model = create_resnet50_model(num_classes=num_classes, freeze_base=True)
        
    model = model.to(device)

    # 4. Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Simple Learning Rate Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.1)

    # 5. Training Loop
    best_val_loss = float('inf')
    
    if os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Resumed successfully! Continuing from epoch {start_epoch+1}...")
    else:
        # Fallback to load the best model weights if they exist but no checkpoint exists,
        if os.path.exists(model_save_path):
             print(f"Found existing best weights at {model_save_path}. Loading them to preserve progress.")
             model.load_state_dict(torch.load(model_save_path, map_location=device))

    early_stop_patience = 4
    epochs_no_improve = 0

    print("Starting Training...")
    
    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()
        
        train_loss, train_acc = train_one_epoch(model, train_dl, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_dl, criterion, device)
        
        scheduler.step(val_loss)

        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{num_epochs} - {epoch_time:.0f}s - "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} - "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save Best Model
        if val_loss < best_val_loss:
            print(f"Validation loss decreased ({best_val_loss:.4f} --> {val_loss:.4f}). Saving model...")
            best_val_loss = val_loss
            model_save_path = os.path.join(models_dir, f'best_{model_name}.pth')
            torch.save(model.state_dict(), model_save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print("Early stopping triggered. Training stopped.")
                break
                
        # Save current state as Checkpoint so user can pause
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }, checkpoint_path)

    print("Training Complete!")

if __name__ == "__main__":
    main()
