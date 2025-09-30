import json
import os
import shutil
import random

# Paths
coco_json = "dataset_fixed.json"    # COCO JSON file
images_dir = "images"               # folder with original images
output_dir = "dataset"             # root for YOLO dataset

# Create output directories
for split in ["train", "val"]:
    os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels", split), exist_ok=True)

# Load COCO JSON
with open(coco_json, "r") as f:
    data = json.load(f)

images_info = {img["id"]: img for img in data["images"]}
annotations = data.get("annotations", [])

# Group annotations by image_id
ann_by_image = {}
for ann in annotations:
    img_id = ann["image_id"]
    ann_by_image.setdefault(img_id, []).append(ann)

# Split images 80/20
all_image_ids = list(images_info.keys())
random.shuffle(all_image_ids)
split_idx = int(0.8 * len(all_image_ids))
train_ids = all_image_ids[:split_idx]
val_ids = all_image_ids[split_idx:]

splits = {"train": train_ids, "val": val_ids}

for split, ids in splits.items():
    for img_id in ids:
        img = images_info[img_id]
        fname = img["file_name"]
        w, h = img["width"], img["height"]

        # Copy image
        src_img = os.path.join(images_dir, fname)
        dst_img = os.path.join(output_dir, "images", split, fname)
        shutil.copy(src_img, dst_img)

        # Write YOLO TXT labels
        txt_file = os.path.join(output_dir, "labels", split, os.path.splitext(fname)[0] + ".txt")
        with open(txt_file, "w") as f:
            for ann in ann_by_image.get(img_id, []):
                cat_id = ann["category_id"]
                x_min, y_min, box_w, box_h = ann["bbox"]

                # Convert to YOLO format (normalized)
                x_center = (x_min + box_w / 2) / w
                y_center = (y_min + box_h / 2) / h
                w_norm = box_w / w
                h_norm = box_h / h

                f.write(f"{cat_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

print("YOLOv8 detection dataset created successfully!")
print(f"Images: {len(train_ids)} train / {len(val_ids)} val")
