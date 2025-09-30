import json

with open("dataset.json", "r") as f:
    data = json.load(f)

for img in data["images"]:
    # Original: "3213a64c-frame_00000.jpg"
    old_name = img["file_name"]
    # Keep only the "frame_00000.jpg" part
    new_name = old_name.split("-")[-1]
    img["file_name"] = new_name

with open("dataset_fixed.json", "w") as f:
    json.dump(data, f, indent=2)
