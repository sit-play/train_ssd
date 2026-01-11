# train_ssd_mobilenet.py
# SSD with MobileNetV3 backbone - compatible with AX650 NPU

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from pycocotools.coco import COCO
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import json

# ============ CONFIG ============
DATA_ROOT = "/home/play/Desktop/train_ssd/dataset/blight_only.v5i.coco"
IMG_SIZE = 1280
BATCH_SIZE = 6
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
NUM_CLASSES = 2  # 4 classes + 1 background
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ================================


class CocoDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, root, ann_file, transforms=None):
        self.root = root
        self.transforms = transforms
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        
        # Get categories
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.cat_ids = [cat['id'] for cat in self.categories]
        self.cat_names = [cat['name'] for cat in self.categories]
        
        # Map category id to continuous index (1-based, 0 is background)
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(self.cat_ids)}
        
        print(f"[{os.path.basename(os.path.dirname(ann_file))}] Classes: {self.cat_names}")
        print(f"[{os.path.basename(os.path.dirname(ann_file))}] Num images: {len(self.ids)}")
        print(f"[{os.path.basename(os.path.dirname(ann_file))}] Num categories: {len(self.cat_ids)}")
    
    def get_num_classes(self):
        return len(self.cat_ids) + 1  # +1 for background
    
    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root, img_info['file_name'])
        
        img = Image.open(img_path).convert("RGB")
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h])
                labels.append(self.cat_id_to_label[ann['category_id']])
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id])
        }
        
        if self.transforms:
            img, target = self.transforms(img, target)
        
        return img, target


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img, target):
        for t in self.transforms:
            img, target = t(img, target)
        return img, target


class ToTensor:
    def __call__(self, img, target):
        img = torchvision.transforms.ToTensor()(img)
        return img, target


class Resize:
    def __init__(self, size):
        self.size = size
    
    def __call__(self, img, target):
        orig_w, orig_h = img.size if hasattr(img, 'size') else (img.shape[2], img.shape[1])
        
        img = torchvision.transforms.Resize((self.size, self.size))(img)
        
        if "boxes" in target and len(target["boxes"]) > 0:
            boxes = target["boxes"]
            scale_x = self.size / orig_w
            scale_y = self.size / orig_h
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
            target["boxes"] = boxes
        
        return img, target


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, img, target):
        if torch.rand(1) < self.p:
            img = torchvision.transforms.functional.hflip(img)
            
            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                w = img.shape[2] if isinstance(img, torch.Tensor) else img.size[0]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes
        
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def create_model(num_classes):
    """Create SSDLite with MobileNetV3 backbone"""
    # Load pretrained model
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    
    # Get anchor generator info
    in_channels = [672, 480, 512, 256, 256, 128]  # MobileNetV3 feature channels
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    # Replace classification head
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=nn.BatchNorm2d
    )
    
    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0
    
    pbar = tqdm(data_loader, desc=f"Epoch {epoch+1}")
    
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Skip empty batches
        valid_targets = [t for t in targets if len(t["boxes"]) > 0]
        if len(valid_targets) == 0:
            continue
        
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        total_loss += losses.item()
        pbar.set_postfix({'loss': f'{losses.item():.4f}'})
    
    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    total_loss = 0
    num_batches = 0
    
    for images, targets in tqdm(data_loader, desc="Validating"):
        # Skip batch with only 1 image (BatchNorm issue)
        if len(images) < 2:
            continue
            
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # For evaluation, we need to switch to train mode temporarily
        model.train()
        loss_dict = model(images, targets)
        model.eval()
        
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        num_batches += 1
    
    return total_loss / max(num_batches, 1)


def main():
    print(f"Using device: {DEVICE}")
    print(f"Data root: {DATA_ROOT}")
    
    # Transforms
    train_transforms = Compose([
        Resize(IMG_SIZE),  # SSDLite uses 320x320
        ToTensor(),
        RandomHorizontalFlip(0.5),
    ])
    
    val_transforms = Compose([
        Resize(IMG_SIZE),
        ToTensor(),
    ])
    
    # Datasets
    train_dataset = CocoDetectionDataset(
        root=os.path.join(DATA_ROOT, "train"),
        ann_file=os.path.join(DATA_ROOT, "train", "_annotations.coco.json"),
        transforms=train_transforms
    )
    
    val_dataset = CocoDetectionDataset(
        root=os.path.join(DATA_ROOT, "valid"),
        ann_file=os.path.join(DATA_ROOT, "valid", "_annotations.coco.json"),
        transforms=val_transforms
    )
    
    # Use num_classes from config or dataset
    num_classes = NUM_CLASSES
    print(f"\nTotal classes (including background): {num_classes}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    # Model
    model = create_model(num_classes)
    model.to(DEVICE)
    
    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=0.0005
    )
    
    # LR Scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=20,
        gamma=0.1
    )
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(NUM_EPOCHS):
        train_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch)
        val_loss = evaluate(model, val_loader, DEVICE)
        
        lr_scheduler.step()
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, "ssdlite_best.pth")
            print(f"  -> Saved best model (loss: {val_loss:.4f})")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, f"ssdlite_epoch_{epoch+1}.pth")
    
    # Save final model
    torch.save(model.state_dict(), "ssdlite_final.pth")
    print("\nTraining complete!")
    print(f"Best validation loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()