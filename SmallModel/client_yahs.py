import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from ultralytics import YOLO
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, mean_squared_error
import numpy as np
from scipy.spatial.distance import cdist
from motmetrics import metrics, MOTAccumulator
from ascnn import ASCNN
from hofsg import HOFSG
from seat import SEAT
import torch.nn.functional as F

import gc

torch.cuda.empty_cache()
gc.collect()

# Define the dataset class
class KITTIDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        label_path = os.path.join(self.label_dir, self.image_files[idx].replace('.png', '.txt'))
        
        image = Image.open(image_path).convert("RGB")
        with open(label_path, 'r') as f:
            labels = f.readlines()

        if self.transform:
            image = self.transform(image)
        
        label_map = torch.zeros((image.size(1), image.size(2)), dtype=torch.long)
        
        for label in labels:
            class_id, x_center, y_center, width, height = map(float, label.strip().split())
            class_id = int(class_id)
            x_center = int(x_center * image.size(2))
            y_center = int(y_center * image.size(1))
            width = int(width * image.size(2))
            height = int(height * image.size(1))
            x_min = max(0, x_center - width // 2)
            y_min = max(0, y_center - height // 2)
            x_max = min(image.size(2), x_center + width // 2)
            y_max = min(image.size(1), y_center + width // 2)
            label_map[y_min:y_max, x_min:x_max] = class_id

        return image, label_map

# Data transformations
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Reduce size to 128x128
    transforms.ToTensor(),
])

# Load dataset
dataset = KITTIDataset(
    image_dir=r'dataset/kitti_new/images/train', 
    label_dir=r'dataset\kitti_new\labels\train', 
    transform=transform
)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)  # Reduced batch size

# Initialize models
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

yolo_model = YOLO("yolov8n.pt").to(device)
ascnn = ASCNN(n_channels=3, num_classes=32).to(device)
hofsg = HOFSG().to(device)
seat = SEAT(num_classes=32, in_channels=35).to(device)  # Updated in_channels to match concatenated input

# Define loss functions and optimizers
criterion = nn.CrossEntropyLoss(ignore_index=-1)
optimizer_yolo = optim.Adam(yolo_model.model.parameters(), lr=0.001)
optimizer_ascnn = optim.Adam(ascnn.parameters(), lr=0.001)
optimizer_hofsg = optim.Adam(hofsg.parameters(), lr=0.001)
optimizer_seat = optim.Adam(seat.parameters(), lr=0.001)

# Define evaluation function
def evaluate_model(model, dataloader, device, criterion, model_type='yolo'):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            print(f"Evaluating batch {i+1}/{len(dataloader)}")
            images, labels = images.to(device), labels.to(device)
            print(f"Image shape: {images.shape}, Labels shape: {labels.shape}")

            if model_type == 'hofsg':
                print("Forward pass HOFSG")
                _, outputs = model(images, images)  # Assuming model takes two inputs
                outputs = F.interpolate(outputs, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
                print(f"Outputs shape after interpolation: {outputs.shape}")
            elif model_type == 'ascnn':
                print("Forward pass ASCNN")
                outputs = model(images)
                outputs = F.interpolate(outputs, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
                print(f"Outputs shape after interpolation: {outputs.shape}")
            elif model_type == 'seat':
                print("Forward pass SEAT")
                # Assuming seg_pred is obtained using ASCNN
                seg_pred = ascnn(images)
                seg_pred_resized = F.interpolate(seg_pred, size=(images.shape[2], images.shape[3]), mode='bilinear', align_corners=True)
                outputs = model(seg_pred_resized, images)  # Providing images as initial_states
                outputs = F.interpolate(outputs, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
                print(f"Outputs shape after interpolation: {outputs.shape}")
            else:
                print("Forward pass YOLO")
                outputs = model(images)
                print(f"Outputs shape: {outputs.shape}")

            # Compute loss
            print("Computing loss")
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            print(f"Loss: {loss.item()}")

            # Collect all predictions and labels
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
            print(f"Batch {i+1} processed")

            # Manually release variables to free up memory
            del images, labels, outputs, preds
            torch.cuda.empty_cache()

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(32)))
    iou = np.mean(np.array(all_preds) == np.array(all_labels))
    rmse = np.sqrt(mean_squared_error(all_labels, all_preds))

    print(f"Total Loss: {total_loss / len(dataloader)}")
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")
    print(f"IoU: {iou}")
    print(f"RMSE: {rmse}")
    print("Confusion Matrix:")
    print(cm)

    return total_loss / len(dataloader), accuracy, precision, recall, f1, cm, iou, rmse

# Initialize logging
log_file = open("training_logs.txt", "w")
log_file.write("epoch,train_loss,val_loss,train_accuracy,val_accuracy,train_precision,val_precision,train_recall,val_recall,train_f1,val_f1,train_iou,val_iou,train_rmse,val_rmse\n")

# Training and evaluation script
num_epochs = 2  # Checked for 1: Acc: 97%; F1 Score: 96%
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
train_precisions = []
val_precisions = []
train_recalls = []
val_recalls = []
train_f1s = []
val_f1s = []
train_ious = []
val_ious = []
train_rmses = []
val_rmses = []

start_time = time.time()
for epoch in range(num_epochs):
    yolo_model.train(data=r'/mnt/c/Client_Final/Client_Final/SmallModel/dataset/kitti_new/kitti.yaml', epochs=num_epochs, device=device)
    print("YOLOv8n Trained")
    ascnn.train()
    hofsg.train()
    seat.train()

    epoch_train_loss = 0.0
    correct_train = 0
    total_train = 0
    all_train_preds = []
    all_train_labels = []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # Check for labels out of range
        unique_labels =
