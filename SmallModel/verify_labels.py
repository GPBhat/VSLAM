import os

def verify_labels(label_dir, image_dir):
    for label_file in os.listdir(label_dir):
        if label_file.endswith('.txt'):
            label_path = os.path.join(label_dir, label_file)
            image_file = label_file.replace('.txt', '.png')
            image_path = os.path.join(image_dir, image_file)
            
            if not os.path.exists(image_path):
                print(f"Warning: Corresponding image for {label_file} not found at {image_path}")
                continue
            
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        print(f"Error in label format for {label_file}: {line}")
                    else:
                        class_id, x_center, y_center, width, height = parts
                        try:
                            class_id = int(class_id)
                            x_center = float(x_center)
                            y_center = float(y_center)
                            width = float(width)
                            height = float(height)
                            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
                                print(f"Error: Label values out of bounds in {label_file}: {line}")
                        except ValueError:
                            print(f"Error: Non-numeric values in {label_file}: {line}")

verify_labels('/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/labels/train', '/home/vaithees/PhD-Projects/Xceligent/ObjectDetection/Testing/SmallModel/dataset/images/train')
