import os
import cv2

# Define class mapping
class_map = {
    'Car': 0,
    'Van': 1,
    'Truck': 2,
    'Pedestrian': 3,
    'Person_sitting': 4,
    'Cyclist': 5,
    'Tram': 6,
    'Misc': 7,
    'DontCare': 8
}

def convert_kitti_to_yolo(label_dir, image_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for label_file in os.listdir(label_dir):
        if label_file.endswith('.txt'):
            image_file = label_file.replace('.txt', '.png')
            image_path = os.path.join(image_dir, image_file)
            img = cv2.imread(image_path)
            img_height, img_width = img.shape[:2]

            with open(os.path.join(label_dir, label_file), 'r') as lf:
                lines = lf.readlines()

            yolo_labels = []
            for line in lines:
                parts = line.strip().split(' ')
                class_name = parts[0]
                if class_name not in class_map:
                    continue
                class_id = class_map[class_name]
                x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                x_center = (x1 + x2) / 2.0 / img_width
                y_center = (y1 + y2) / 2.0 / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                yolo_labels.append(f"{class_id} {x_center} {y_center} {width} {height}")

            output_file_path = os.path.join(output_dir, label_file)
            with open(output_file_path, 'w') as of:
                of.write("\n".join(yolo_labels))

# Define paths
kitti_label_dir = '/home/vaithees/Downloads/data_object_label_2/training/label_2'  # path to KITTI label files
kitti_image_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/images/train'  # path to KITTI image files
yolo_output_dir = '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/labels'   # path to save YOLO label files

# Convert KITTI labels to YOLO format
convert_kitti_to_yolo(kitti_label_dir, kitti_image_dir, yolo_output_dir)
