# train_ssd_coco.py
# SSD Training with COCO format dataset (Roboflow export)

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from torchvision.models.detection.ssd import SSDClassificationHead
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from PIL import Image
import os
import numpy as np
from tqdm import tqdm

# ============ CONFIG ============
DATA_ROOT = "/home/play/Desktop/train_ssd/dataset/blight_only.v2i.coco"
BATCH_SIZE = 1
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ================================


class CocoDetectionDataset(torch.utils.data.Dataset):
    """COCO format dataset for object detection"""
    
    def __init__(self, root, split="train", transforms=None):
        self.root = root
        self.split = split
        self.transforms = transforms
        
        # Load COCO annotations
        ann_file = os.path.join(root, split, "_annotations.coco.json")
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        
        # Get category mapping (COCO category_id -> contiguous id)
        self.cat_ids = self.coco.getCatIds()
        self.cat_to_label = {cat_id: i + 1 for i, cat_id in enumerate(self.cat_ids)}  # +1 for background
        
        # Print dataset info
        cats = self.coco.loadCats(self.cat_ids)
        print(f"\n[{split}] Classes: {[c['name'] for c in cats]}")
        print(f"[{split}] Num images: {len(self.ids)}")
        print(f"[{split}] Num categories: {len(self.cat_ids)}")
        
    def __getitem__(self, idx):
        img_id = self.ids[idx]
        
        # Load image
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root, self.split, img_info['file_name'])
        img = Image.open(img_path).convert("RGB")
        
        # Load annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        labels = []
        
        for ann in anns:
            # COCO bbox format: [x, y, width, height]
            x, y, w, h = ann['bbox']
            # Convert to [x1, y1, x2, y2]
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_to_label[ann['category_id']])
        
        # Handle empty annotations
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
    
    def __len__(self):
        return len(self.ids)
    
    def get_num_classes(self):
        """Returns num_classes including background"""
        return len(self.cat_ids) + 1


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms
    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = torchvision.transforms.functional.to_tensor(image)
        return image, target


class Resize:
    def __init__(self, size=300):
        self.size = size
    
    def __call__(self, image, target):
        orig_w, orig_h = image.shape[2], image.shape[1]
        
        # Resize image
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0), 
            size=(self.size, self.size),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)
        
        # Scale boxes
        if len(target["boxes"]) > 0:
            scale_x = self.size / orig_w
            scale_y = self.size / orig_h
            target["boxes"][:, [0, 2]] *= scale_x
            target["boxes"][:, [1, 3]] *= scale_y
        
        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, target):
        if torch.rand(1) < self.prob:
            image = image.flip(-1)
            if len(target["boxes"]) > 0:
                width = image.shape[-1]
                boxes = target["boxes"]
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
                target["boxes"] = boxes
        return image, target


def get_transforms(train=True):
    transforms = [ToTensor(), Resize(300)]
    if train:
        transforms.append(RandomHorizontalFlip(0.5))
    return Compose(transforms)


def create_ssd_model(num_classes):
    """Create SSD300 model with custom number of classes"""
    # Load pretrained SSD300
    model = ssd300_vgg16(weights=SSD300_VGG16_Weights.DEFAULT)
    
    # Get anchor configuration
    in_channels = [512, 1024, 512, 256, 256, 256]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    # Replace classification head for new number of classes
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes
    )
    
    return model


def collate_fn(batch):
    return tuple(zip(*batch))


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0
    
    pbar = tqdm(data_loader, desc=f"Epoch {epoch+1}")
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        total_loss += losses.item()
        pbar.set_postfix({"loss": f"{losses.item():.4f}"})
    
    return total_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    total_loss = 0
    
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Get losses in eval mode
        model.train()  # Temporarily set to train to get losses
        loss_dict = model(images, targets)
        model.eval()
        
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
    
    return total_loss / len(data_loader)


def main():
    print(f"Using device: {DEVICE}")
    print(f"Data root: {DATA_ROOT}")
    
    # Create datasets
    train_dataset = CocoDetectionDataset(
        DATA_ROOT, split="train", transforms=get_transforms(train=True)
    )
    val_dataset = CocoDetectionDataset(
        DATA_ROOT, split="valid", transforms=get_transforms(train=False)
    )
    
    num_classes = train_dataset.get_num_classes()
    print(f"\nTotal classes (including background): {num_classes}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn
    )
    
    # Create model
    print(f"\nCreating SSD300 model with {num_classes} classes...")
    model = create_ssd_model(num_classes)
    model.to(DEVICE)
    
    # Optimizer and scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=15, gamma=0.1
    )
    
    # Training loop
    print(f"\nStarting training for {NUM_EPOCHS} epochs...")
    best_val_loss = float('inf')
    
    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch)
        
        # Validate
        val_loss = evaluate(model, val_loader, DEVICE)
        
        # Update learning rate
        lr_scheduler.step()
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "ssd300_best.pth")
            print(f"  -> Saved best model (val_loss: {val_loss:.4f})")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, f"ssd300_checkpoint_epoch{epoch+1}.pth")
    
    # Save final model
    torch.save(model.state_dict(), "ssd300_final.pth")
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Models saved: ssd300_best.pth, ssd300_final.pth")


if __name__ == "__main__":
    main()