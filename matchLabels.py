import os

labels_root = "dataset/labels"
# Map your original IDs -> YOLO IDs (0-based)
class_map = {1: 0, 2: 1, 3: 2}  

for split in ["train", "val"]:
    folder = os.path.join(labels_root, split)
    for file_name in os.listdir(folder):
        if file_name.endswith(".txt"):
            file_path = os.path.join(folder, file_name)
            with open(file_path, "r") as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                orig_class = int(parts[0])
                if orig_class in class_map:
                    parts[0] = str(class_map[orig_class])  # remap class ID
                    new_lines.append(" ".join(parts))
                else:
                    # remove unknown classes
                    print(f"Removed unknown class {orig_class} in {file_path}")
            
            # Write back
            with open(file_path, "w") as f:
                f.write("\n".join(new_lines) + "\n")

print("All label files remapped to 0, 1, 2 for YOLO format.")
