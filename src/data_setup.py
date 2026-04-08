import os
import shutil
import kagglehub
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Dataset
from typing import Tuple

class DatasetWrapper(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
        
    def __len__(self):
        return len(self.subset)

def download_and_extract_data(target_dir: str = "data"):
    """
    Downloads the PlantVillage dataset (emmarex/plantdisease) and recursively 
    finds the correct class directory (it's often deeply nested).
    """
    print("Downloading dataset using kagglehub...")
    path = kagglehub.dataset_download("emmarex/plantdisease")
    print(f"Dataset downloaded to: {path}")
    
    os.makedirs(target_dir, exist_ok=True)
    dest_path = os.path.join(target_dir, "Full_PlantVillage")
    
    if os.path.exists(dest_path):
        shutil.rmtree(dest_path)
        
    print("Organizing plant class folders (Tomato, Potato, Pepper)...")
    
    # We look for the folder that has the MOST subdirectories
    best_folder = path
    max_dirs = 0
    for root, dirs, files in os.walk(path):
        # We explicitly skip any folder named "PlantVillage" to avoid the common duplication bug
        filtered_dirs = [d for d in dirs if d.lower() != "plantvillage"]
        if len(filtered_dirs) > max_dirs:
            max_dirs = len(filtered_dirs)
            best_folder = root
            
    print(f"Found {max_dirs} plant classes in: {best_folder}")
    print(f"Copying classes to {dest_path}...")
    
    try:
         # We ignore any inner folder named "PlantVillage" to keep the classes clean
         shutil.copytree(best_folder, dest_path, dirs_exist_ok=True, 
                         ignore=shutil.ignore_patterns('PlantVillage', 'plantvillage'))
         print("Setup complete! All 3 plants (Tomato, Potato, Pepper) are ready.")
    except Exception as e:
         print(f"Error organizing data: {e}")
        
    return dest_path

def create_dataloaders(
    data_dir: str, 
    batch_size: int = 32, 
    img_size: int = 224, 
    split_ratio: float = 0.8,
    subset_fraction: float = 0.30  # Increased to 30% for much better accuracy today!
) -> Tuple[DataLoader, DataLoader, list]:
    """
    Creates training and validation dataloaders.
    """
    # Define transformations for training and validation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], # ImageNet standards
                             std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    print(f"Loading data from {data_dir}...")
    # Load the whole dataset using ImageFolder
    # Assuming data_dir contains subfolders for each class
    dataset = datasets.ImageFolder(root=data_dir)
    class_names = dataset.classes
    
    # Split the dataset into train and val
    train_size = int(split_ratio * len(dataset))
    val_size = len(dataset) - train_size
    
    # Let's recreate dataset without transforms, random split, then wrap
    raw_dataset = datasets.ImageFolder(root=data_dir)
    train_subset, val_subset = random_split(raw_dataset, [train_size, val_size])
    
    # --- SPEED OPTIMIZATION ---
    # Take only a small fraction of the data to drastically speed up CPU training
    if subset_fraction < 1.0:
        small_train_size = int(len(train_subset) * subset_fraction)
        small_val_size = int(len(val_subset) * subset_fraction)
        train_subset = torch.utils.data.Subset(train_subset, range(small_train_size))
        val_subset = torch.utils.data.Subset(val_subset, range(small_val_size))
        print(f"*** Reduced dataset to {subset_fraction*100}% of original size for FAST training ***")
    
    train_dataset = DatasetWrapper(train_subset, transform=train_transform)
    val_dataset = DatasetWrapper(val_subset, transform=val_transform)

    print(f"Total images: {len(dataset)}")
    print(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")
    print(f"Number of classes: {len(class_names)}")

    # Create DataLoaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=os.cpu_count() or 1,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=os.cpu_count() or 1,
        pin_memory=True
    )
    
    return train_dataloader, val_dataloader, class_names

if __name__ == "__main__":
    # Test the pipeline
    dest_dir = download_and_extract_data("data")
    
    # Since download path might have a subfolder containing the actual classes:
    # Let's walk the directory to find the level with class folders
    def find_classes_dir(directory):
        for root, dirs, files in os.walk(directory):
            if len(dirs) > 5: # Assuming more than 5 classes
                # This root likely contains the class folders
                return root
        return directory
        
    actual_data_dir = find_classes_dir(dest_dir)
    print(f"Found class folders in: {actual_data_dir}")
    
    train_dl, val_dl, classes = create_dataloaders(actual_data_dir, batch_size=32)
