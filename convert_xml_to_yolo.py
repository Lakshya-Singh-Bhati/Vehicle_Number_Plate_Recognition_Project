import os
import xml.etree.ElementTree as ET
import random
import shutil

# Paths
RAW_DIR = "dataset/raw/State-wise_OLX"
OUTPUT_DIR = "dataset"

# Create folders
for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# Function to convert XML → YOLO
def convert_xml_to_yolo(xml_file, img_width, img_height):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    yolo_annotations = []

    for obj in root.findall("object"):
        label = obj.find("name").text
        
        # Assuming only one class: number plate
        class_id = 0
        
        bbox = obj.find("bndbox")
        xmin = int(bbox.find("xmin").text)
        ymin = int(bbox.find("ymin").text)
        xmax = int(bbox.find("xmax").text)
        ymax = int(bbox.find("ymax").text)

        # Convert to YOLO format
        x_center = (xmin + xmax) / 2 / img_width
        y_center = (ymin + ymax) / 2 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height

        yolo_annotations.append(f"{class_id} {x_center} {y_center} {width} {height}")

    return yolo_annotations

# Collect all files
all_files = []
for root_dir, _, files in os.walk(RAW_DIR):
    for file in files:
        if file.endswith(".xml"):
            xml_path = os.path.join(root_dir, file)
            img_path = xml_path.replace(".xml", ".jpg")
            if os.path.exists(img_path):
                all_files.append((xml_path, img_path))

# Shuffle & split
random.shuffle(all_files)
split = int(0.8 * len(all_files))
train_files = all_files[:split]
val_files = all_files[split:]

# Process function
def process(files, split_type):
    for xml_path, img_path in files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)

        yolo_data = convert_xml_to_yolo(xml_path, width, height)

        # File names
        filename = os.path.basename(img_path)
        name = filename.replace(".jpg", "")

        # Save image
        shutil.copy(img_path, f"{OUTPUT_DIR}/images/{split_type}/{filename}")

        # Save label
        with open(f"{OUTPUT_DIR}/labels/{split_type}/{name}.txt", "w") as f:
            f.write("\n".join(yolo_data))

# Run
process(train_files, "train")
process(val_files, "val")

print("✅ Conversion Complete!")