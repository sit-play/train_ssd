# fix_dataset.py
import json
import shutil
import os

# Load annotations
with open('dataset/blight_only.v5i.coco/train/_annotations.coco.json') as f:
    data = json.load(f)

# New categories (skip class 0)
new_categories = [
    {"id": 0, "name": "disease_leaf_blight"}
]

# Map old -> new class IDs
class_map = {1: 0}  # old_id -> new_id

# Filter annotations
new_annotations = []
for ann in data['annotations']:
    old_id = ann['category_id']
    if old_id in class_map:
        ann['category_id'] = class_map[old_id]
        new_annotations.append(ann)

# Update
data['categories'] = new_categories
data['annotations'] = new_annotations

# Save
with open('dataset/blight_only.v2i.coco/train/_annotations_fixed.coco.json', 'w') as f:
    json.dump(data, f)

print(f"Fixed: {len(new_annotations)} annotations, 3 classes")