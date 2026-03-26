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
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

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
        unique_labels = torch.unique(labels)
        print("Unique labels in batch: ", unique_labels)
        if (unique_labels >= 32).any() or (unique_labels < 0).any():
            print(f"Found labels out of range: {unique_labels[unique_labels >= 32]} or {unique_labels[unique_labels < 0]}")
            continue

        # Zero the parameter gradients
        optimizer_ascnn.zero_grad()
        optimizer_hofsg.zero_grad()
        optimizer_seat.zero_grad()
        print("Finished Zero the parameter gradients")

        # Forward pass ASCNN
        seg_pred = ascnn(images)
        seg_loss = criterion(seg_pred, labels)
        print("Finished Forward pass ASCNN")

        # Forward pass HOFSG
        hofsg_optical, hofsg_seg = hofsg(images, images)  # Using same images as placeholders
        hofsg_seg_resized = F.interpolate(hofsg_seg, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
        hofsg_loss = criterion(hofsg_seg_resized, labels)
        print("Finished Forward pass HOFSG")

        # Forward pass SEAT
        seg_pred_resized = F.interpolate(seg_pred, size=(images.shape[2], images.shape[3]), mode='bilinear', align_corners=True)
        seat_pred = seat(seg_pred_resized, images)  # Using images as initial_states
        seat_pred_resized = F.interpolate(seat_pred, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
        seat_loss = criterion(seat_pred_resized, labels)
        print("Finished Forward pass SEAT")

        # Compute total loss
        total_loss = seg_loss + hofsg_loss + seat_loss

        # Backward pass and optimization
        total_loss.backward()
        optimizer_ascnn.step()
        optimizer_hofsg.step()
        optimizer_seat.step()

        epoch_train_loss += total_loss.item()
        correct_train += (torch.argmax(seg_pred, dim=1) == labels).sum().item()
        total_train += labels.numel()
        all_train_preds.extend(torch.argmax(seg_pred, dim=1).cpu().numpy().flatten())
        all_train_labels.extend(labels.cpu().numpy().flatten())

        print(f"Epoch [{epoch+1}/{num_epochs}], Total Loss: {total_loss.item():.4f}")

    # Calculate training metrics
    train_loss = epoch_train_loss / len(dataloader)
    train_accuracy = correct_train / total_train
    train_precision = precision_score(all_train_labels, all_train_preds, average='weighted', zero_division=0)
    train_recall = recall_score(all_train_labels, all_train_preds, average='weighted')
    train_f1 = f1_score(all_train_labels, all_train_preds, average='weighted')
    train_iou = np.mean(np.array(all_train_preds) == np.array(all_train_labels))
    train_rmse = np.sqrt(mean_squared_error(all_train_labels, all_train_preds))

    train_losses.append(train_loss)
    train_accuracies.append(train_accuracy)
    train_precisions.append(train_precision)
    train_recalls.append(train_recall)
    train_f1s.append(train_f1)
    train_ious.append(train_iou)
    train_rmses.append(train_rmse)

    # Validate the models
    val_loss, val_accuracy, val_precision, val_recall, val_f1, _, val_iou, val_rmse = evaluate_model(ascnn, dataloader, device, criterion, model_type='ascnn')
    
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)
    val_precisions.append(val_precision)
    val_recalls.append(val_recall)
    val_f1s.append(val_f1)
    val_ious.append(val_iou)
    val_rmses.append(val_rmse)

    # Log results
    log_file.write(f"{epoch+1},{train_loss},{val_loss},{train_accuracy},{val_accuracy},{train_precision},{val_precision},{train_recall},{val_recall},{train_f1},{val_f1},{train_iou},{val_iou},{train_rmse},{val_rmse}\n")

log_file.close()
end_time = time.time()

# Evaluate each model
ascnn_loss, ascnn_accuracy, ascnn_precision, ascnn_recall, ascnn_f1, ascnn_cm, ascnn_iou, ascnn_rmse = evaluate_model(ascnn, dataloader, device, criterion, model_type='ascnn')
hofsg_loss, hofsg_accuracy, hofsg_precision, hofsg_recall, hofsg_f1, hofsg_cm, hofsg_iou, hofsg_rmse = evaluate_model(hofsg, dataloader, device, criterion, model_type='hofsg')
seat_loss, seat_accuracy, seat_precision, seat_recall, seat_f1, seat_cm, seat_iou, seat_rmse = evaluate_model(seat, dataloader, device, criterion, model_type='seat')

# Print results to a notepad
with open("evaluation_result.txt", "w") as f:
    f.write(f"ASCNN - Loss: {ascnn_loss:.4f}, Accuracy: {ascnn_accuracy:.4f}, Precision: {ascnn_precision:.4f}, Recall: {ascnn_recall:.4f}, F1 Score: {ascnn_f1:.4f}, IoU: {ascnn_iou:.4f}, RMSE: {ascnn_rmse:.4f}\n")
    f.write(f"HOFSG - Loss: {hofsg_loss:.4f}, Accuracy: {hofsg_accuracy:.4f}, Precision: {hofsg_precision:.4f}, Recall: {hofsg_recall:.4f}, F1 Score: {hofsg_f1:.4f}, IoU: {hofsg_iou:.4f}, RMSE: {hofsg_rmse:.4f}\n")
    f.write(f"SEAT - Loss: {seat_loss:.4f}, Accuracy: {seat_accuracy:.4f}, Precision: {seat_precision:.4f}, Recall: {seat_recall:.4f}, F1 Score: {seat_f1:.4f}, IoU: {seat_iou:.4f}, RMSE: {seat_rmse:.4f}\n")
    f.write(f"Training time: {end_time - start_time:.2f} seconds\n")

print("Evaluation results saved to evaluation_results.txt")

# Save the model
torch.save({
    'ascnn_state_dict': ascnn.state_dict(),
    'hofsg_state_dict': hofsg.state_dict(),
    'seat_state_dict': seat.state_dict(),
    'yolo_state_dict': yolo_model.model.state_dict()
}, 'YAHS.pth')

print("YAHS model saved as YAHS.pth")

# Plot results
epochs = range(1, num_epochs + 1)

plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot(epochs, train_losses, 'b', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(epochs, train_accuracies, 'b', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(2, 2, 3)
plt.plot(epochs, train_precisions, 'b', label='Training precision')
plt.plot(epochs, val_precisions, 'r', label='Validation precision')
plt.title('Training and validation precision')
plt.xlabel('Epochs')
plt.ylabel('Precision')
plt.legend()

plt.subplot(2, 2, 4)
plt.plot(epochs, train_recalls, 'b', label='Training recall')
plt.plot(epochs, val_recalls, 'r', label='Validation recall')
plt.title('Training and validation recall')
plt.xlabel('Epochs')
plt.ylabel('Recall')
plt.legend()

plt.tight_layout()
plt.savefig('training_validation_metrics_5.png')
plt.show()

print("Training and validation metrics plotted and saved.")

""" # Extract bounding boxes from segmentation maps
def extract_boxes(segmentation_map):
    boxes = []
    for class_id in range(1, 32):  # assuming class ids are 1 to 31
        mask = (segmentation_map == class_id).cpu().numpy()
        if mask.sum() == 0:
            continue
        ys, xs = np.where(mask)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        boxes.append([x_min, y_min, x_max, y_max])
    return np.array(boxes)

# Evaluate tracking performance
def evaluate_tracking(model, dataloader, device, acc):
    model.eval()
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            print(f"Evaluating tracking for batch {i+1}/{len(dataloader)}")
            images, labels = images.to(device), labels.to(device)
            seg_pred = model(images)
            seg_pred_resized = F.interpolate(seg_pred, size=(labels.shape[1], labels.shape[2]), mode='bilinear', align_corners=True)
            pred_boxes = extract_boxes(seg_pred_resized)
            gt_boxes = extract_boxes(labels)
            distance_matrix = cdist(pred_boxes, gt_boxes, metric='euclidean')
            acc.update(
                [i]*len(pred_boxes),
                [i]*len(gt_boxes),
                distance_matrix
            )

acc = MOTAccumulator(auto_id=True)
# evaluate_tracking(ascnn, dataloader, device, acc)

# mh = metrics.create()
# summary = mh.compute(acc, metrics=['mota', 'motp'], name='summary')

# with open("tracking_results.txt", "w") as f:
#     f.write(str(summary))

# print("Tracking evaluation results saved to tracking_results.txt") """
