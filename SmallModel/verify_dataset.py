import os

def verify_dataset(image_dir, label_dir):
    images = set([f.replace('.png', '') for f in os.listdir(image_dir) if f.endswith('.png')])
    labels = set([f.replace('.txt', '') for f in os.listdir(label_dir) if f.endswith('.txt')])

    missing_labels = images - labels
    missing_images = labels - images

    if missing_labels:
        print("Missing labels for images:", missing_labels)
    if missing_images:
        print("Missing images for labels:", missing_images)

    if not missing_labels and not missing_images:
        print("Dataset is correctly paired.")

verify_dataset(
    '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/images/train', 
    '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/labels/train'
)
