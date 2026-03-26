import os
import shutil
from sklearn.model_selection import train_test_split

# Paths to the KITTI dataset
images_path = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/KITTI/images/train'
labels_path = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/KITTI/labels/train'

# Get a list of all image files
image_files = [f for f in os.listdir(images_path) if os.path.isfile(os.path.join(images_path, f))]
label_files = [f.replace('.png', '.txt') for f in image_files]

# Split the dataset
train_images, val_images, train_labels, val_labels = train_test_split(image_files, label_files, test_size=0.2, random_state=42)

# Create directories for the split dataset
os.makedirs('/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/images/train', exist_ok=True)
os.makedirs('/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/images/val', exist_ok=True)
os.makedirs('/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/labels/train', exist_ok=True)
os.makedirs('/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/labels/val', exist_ok=True)

# Move the files to the respective directories
for img in train_images:
    shutil.move(os.path.join(images_path, img), '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/images/train/' + img)
for lbl in train_labels:
    shutil.move(os.path.join(labels_path, lbl), '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/labels/train/' + lbl)
for img in val_images:
    shutil.move(os.path.join(images_path, img), '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/images/val/' + img)
for lbl in val_labels:
    shutil.move(os.path.join(labels_path, lbl), '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/kitti_new/labels/val/' + lbl)
