import os
import shutil
import random

# Define directories
train_img_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_image_2/training/image_2'
train_label_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/training/label_2'
val_img_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_image_2/testing/image_2'
val_label_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/testing/label_2'

# Ensure the validation directories exist
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_label_dir, exist_ok=True)

# List all training images
images = [f for f in os.listdir(train_img_dir) if f.endswith('.png')]
random.shuffle(images)

# Define the split ratio (e.g., 20% for validation)
split_ratio = 0.2
num_val_images = int(len(images) * split_ratio)

# Move a subset of images and their labels to the validation set
for img in images[:num_val_images]:
    img_path = os.path.join(train_img_dir, img)
    label_path = os.path.join(train_label_dir, img.replace('.png', '.txt'))

    val_img_path = os.path.join(val_img_dir, img)
    val_label_path = os.path.join(val_label_dir, img.replace('.png', '.txt'))

    # Move image file
    if os.path.exists(img_path):
        shutil.move(img_path, val_img_path)
    else:
        print(f"Image file {img_path} not found, skipping.")

    # Move label file
    if os.path.exists(label_path):
        shutil.move(label_path, val_label_path)
    else:
        print(f"Label file {label_path} not found, skipping.")

print("Data split complete.")
