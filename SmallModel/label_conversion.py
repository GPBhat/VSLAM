import os
import cv2

# Paths to the KITTI labels and images
labels_dir_train = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/training/label_2'
images_dir_train = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_image_2/training/image_2'
labels_dir_val = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/testing/label_2'
images_dir_val = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_image_2/testing/image_2'

# Output directories for YOLO labels
output_dir_train = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/training/yolo_labels'
output_dir_val = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/data_object_label_2/testing/yolo_labels'
os.makedirs(output_dir_train, exist_ok=True)
os.makedirs(output_dir_val, exist_ok=True)

# Mapping KITTI class names to YOLO class IDs
class_mapping = {
    'Car': 0,
    'Van': 1,
    'Truck': 2,
    'Pedestrian': 3,
    'Person_sitting': 4,
    'Cyclist': 5,
    'Tram': 6,
    'Misc': 7,
    'DontCare': -1  # We will ignore DontCare objects
}

def convert_kitti_to_yolo(label_file, image_file, output_dir):
    with open(label_file, 'r') as f:
        lines = f.readlines()

    # Load the image to get its dimensions
    image = cv2.imread(image_file)
    if image is None:
        print(f"Warning: Image file {image_file} not found or unable to open.")
        return

    img_height, img_width = image.shape[:2]

    yolo_labels = []

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 8:
            print(f"Warning: Label file {label_file} has incorrect format: {line}")
            continue

        class_name = parts[0]
        if class_name in class_mapping:
            class_id = class_mapping[class_name]
            if class_id == -1:
                continue  # Ignore DontCare objects

            # Get bounding box coordinates
            try:
                x_min = float(parts[4])
                y_min = float(parts[5])
                x_max = float(parts[6])
                y_max = float(parts[7])
            except ValueError as e:
                print(f"Warning: Error parsing bounding box coordinates in {label_file}: {e}")
                continue

            # Convert to YOLO format
            x_center = (x_min + x_max) / 2.0 / img_width
            y_center = (y_min + y_max) / 2.0 / img_height
            width = (x_max - x_min) / img_width
            height = (y_max - y_min) / img_height

            yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # Save YOLO labels to a new file
    output_file = os.path.join(output_dir, os.path.basename(label_file))
    with open(output_file, 'w') as f:
        f.write('\n'.join(yolo_labels))

    if yolo_labels:
        print(f"Converted {label_file} to {output_file} with {len(yolo_labels)} labels.")
    else:
        print(f"Warning: No valid labels found for {label_file}. File {output_file} will be empty.")

# Convert all KITTI labels to YOLO format for training
print("Converting training labels...")
for label_file in os.listdir(labels_dir_train):
    if label_file.endswith('.txt'):
        image_file = os.path.join(images_dir_train, label_file.replace('.txt', '.png'))
        if os.path.exists(image_file):
            convert_kitti_to_yolo(os.path.join(labels_dir_train, label_file), image_file, output_dir_train)
        else:
            print(f"Image file {image_file} not found, skipping {label_file}")

# Convert all KITTI labels to YOLO format for validation
print("Converting validation labels...")
for label_file in os.listdir(labels_dir_val):
    if label_file.endswith('.txt'):
        image_file = os.path.join(images_dir_val, label_file.replace('.txt', '.png'))
        if os.path.exists(image_file):
            convert_kitti_to_yolo(os.path.join(labels_dir_val, label_file), image_file, output_dir_val)
        else:
            print(f"Image file {image_file} not found, skipping {label_file}")
    else:
        print(f"Validation label file {label_file} does not end with .txt, skipping.")

print("Conversion complete.")
