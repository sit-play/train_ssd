# dataset.py
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import xml.etree.ElementTree as ET

class CustomDataset(Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        self.imgs = sorted(os.listdir(os.path.join(root, "images")))
        self.annotations = sorted(os.listdir(os.path.join(root, "annotations")))
        
    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.root, "images", self.imgs[idx])
        img = Image.open(img_path).convert("RGB")
        
        # Load annotation (Pascal VOC format)
        annot_path = os.path.join(self.root, "annotations", 
                                   self.imgs[idx].replace(".jpg", ".xml"))
        boxes, labels = self.parse_voc_xml(annot_path)
        
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }
        
        if self.transforms:
            img, target = self.transforms(img, target)
            
        return img, target
    
    def parse_voc_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        boxes = []
        labels = []
        
        # แก้ class_map ตาม dataset ของคุณ
        class_map = {"bottle": 1, "can": 2}  # 0 = background
        
        for obj in root.findall("object"):
            label = obj.find("name").text
            if label not in class_map:
                continue
                
            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)
            
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(class_map[label])
            
        return boxes, labels
    
    def __len__(self):
        return len(self.imgs)