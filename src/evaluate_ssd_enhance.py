# evaluate_ssd.py
# Comprehensive evaluation script for SSD model with YOLO-style metrics

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
import os
import numpy as np
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd

# ============ CONFIG ============
MODEL_PATH = "ssdlite_best.pth"
DATA_ROOT = "/home/play/Desktop/train_ssd/dataset/blight_only.v5i.coco"
OUTPUT_DIR = "evaluation_results"  # <--- ชื่อโฟลเดอร์ที่จะเก็บผลลัพธ์
IMG_SIZE = 1280
NUM_CLASSES = 2
CONF_THRESHOLDS = np.linspace(0.0, 1.0, 101)
IOU_THRESHOLD = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "background",
    "disease_leaf_blight"
]
# ================================


class CocoDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, root, ann_file, transforms=None):
        self.root = root
        self.transforms = transforms
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.cat_ids = [cat['id'] for cat in self.categories]
        self.cat_names = [cat['name'] for cat in self.categories]
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(self.cat_ids)}
    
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


def collate_fn(batch):
    return tuple(zip(*batch))


def load_model(model_path, num_classes, device):
    """Load trained SSDLite model"""
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    
    in_channels = [672, 480, 512, 256, 256, 128]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=nn.BatchNorm2d
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model


def calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    iou = inter_area / (box1_area + box2_area - inter_area + 1e-6)
    return iou


@torch.no_grad()
def evaluate_model(model, data_loader, device, conf_threshold=0.5, iou_threshold=0.5):
    """Evaluate model and return predictions with ground truths"""
    model.eval()
    
    all_predictions = []
    all_ground_truths = []
    
    for images, targets in tqdm(data_loader, desc="Evaluating"):
        images = [img.to(device) for img in images]
        
        # Get predictions
        outputs = model(images)
        
        # Process each image
        for i, output in enumerate(outputs):
            pred_boxes = output['boxes'].cpu().numpy()
            pred_labels = output['labels'].cpu().numpy()
            pred_scores = output['scores'].cpu().numpy()
            
            gt_boxes = targets[i]['boxes'].numpy()
            gt_labels = targets[i]['labels'].numpy()
            
            # Filter predictions by confidence
            mask = pred_scores >= conf_threshold
            pred_boxes = pred_boxes[mask]
            pred_labels = pred_labels[mask]
            pred_scores = pred_scores[mask]
            
            # Match predictions to ground truths
            matched_gt = set()
            
            for pred_idx in range(len(pred_boxes)):
                pred_box = pred_boxes[pred_idx]
                pred_label = pred_labels[pred_idx]
                pred_score = pred_scores[pred_idx]
                
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx in range(len(gt_boxes)):
                    if gt_idx in matched_gt:
                        continue
                    
                    gt_box = gt_boxes[gt_idx]
                    gt_label = gt_labels[gt_idx]
                    
                    if pred_label == gt_label:
                        iou = calculate_iou(pred_box, gt_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold:
                    matched_gt.add(best_gt_idx)
                    all_predictions.append({
                        'label': pred_label,
                        'score': pred_score,
                        'matched': True
                    })
                else:
                    all_predictions.append({
                        'label': pred_label,
                        'score': pred_score,
                        'matched': False
                    })
            
            # Add unmatched ground truths as false negatives
            for gt_idx in range(len(gt_boxes)):
                if gt_idx not in matched_gt:
                    all_ground_truths.append({
                        'label': gt_labels[gt_idx],
                        'missed': True
                    })
    
    return all_predictions, all_ground_truths


def calculate_metrics_at_threshold(predictions, ground_truths, conf_threshold):
    """Calculate precision, recall, F1 for a given confidence threshold"""
    filtered_preds = [p for p in predictions if p['score'] >= conf_threshold]
    
    tp = sum(1 for p in filtered_preds if p['matched'])
    fp = sum(1 for p in filtered_preds if not p['matched'])
    fn = len(ground_truths) + sum(1 for p in predictions if p['score'] < conf_threshold and p['matched'])
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1


def plot_pr_curve(predictions, ground_truths, save_path):
    """Plot Precision-Recall curve"""
    precisions = []
    recalls = []
    
    for conf_thresh in CONF_THRESHOLDS:
        p, r, _ = calculate_metrics_at_threshold(predictions, ground_truths, conf_thresh)
        precisions.append(p)
        recalls.append(r)
    
    ap = np.trapz(precisions, recalls)
    
    plt.figure(figsize=(10, 6))
    plt.plot(recalls, precisions, linewidth=2, label=f'AP = {ap:.3f}')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path} (AP = {ap:.3f})")
    return ap


def plot_f1_curve(predictions, ground_truths, save_path):
    """Plot F1-Confidence curve"""
    f1_scores = []
    
    for conf_thresh in CONF_THRESHOLDS:
        _, _, f1 = calculate_metrics_at_threshold(predictions, ground_truths, conf_thresh)
        f1_scores.append(f1)
    
    best_f1 = max(f1_scores)
    best_conf = CONF_THRESHOLDS[np.argmax(f1_scores)]
    
    plt.figure(figsize=(10, 6))
    plt.plot(CONF_THRESHOLDS, f1_scores, linewidth=2, label=f'Best F1 = {best_f1:.3f} @ {best_conf:.2f}')
    plt.xlabel('Confidence Threshold', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('F1-Confidence Curve', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path} (Best F1 = {best_f1:.3f})")
    return best_f1, best_conf


def plot_recall_curve(predictions, ground_truths, save_path):
    """Plot Recall-Confidence curve"""
    recalls = []
    
    for conf_thresh in CONF_THRESHOLDS:
        _, r, _ = calculate_metrics_at_threshold(predictions, ground_truths, conf_thresh)
        recalls.append(r)
    
    plt.figure(figsize=(10, 6))
    plt.plot(CONF_THRESHOLDS, recalls, linewidth=2)
    plt.xlabel('Confidence Threshold', fontsize=12)
    plt.ylabel('Recall', fontsize=12)
    plt.title('Recall-Confidence Curve', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path}")


def plot_precision_curve(predictions, ground_truths, save_path):
    """Plot Precision-Confidence curve"""
    precisions = []
    
    for conf_thresh in CONF_THRESHOLDS:
        p, _, _ = calculate_metrics_at_threshold(predictions, ground_truths, conf_thresh)
        precisions.append(p)
    
    plt.figure(figsize=(10, 6))
    plt.plot(CONF_THRESHOLDS, precisions, linewidth=2)
    plt.xlabel('Confidence Threshold', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Confidence Curve', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path}")


def plot_confusion_matrix(predictions, ground_truths, class_names, save_path):
    """Plot confusion matrix"""
    y_true = []
    y_pred = []
    
    for p in predictions:
        if p['matched']:
            y_true.append(p['label'])
            y_pred.append(p['label'])
        else:
            y_pred.append(p['label'])
            y_true.append(0)
    
    for gt in ground_truths:
        if gt['missed']:
            y_true.append(gt['label'])
            y_pred.append(0)
    
    if len(y_true) == 0:
        print("No data for confusion matrix")
        return
    
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path}")
    
    # Normalized version
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Normalized Confusion Matrix', fontsize=14)
    plt.tight_layout()
    
    # Save Normalized CM in the same directory
    norm_save_path = save_path.replace('.png', '_normalized.png')
    plt.savefig(norm_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {norm_save_path}")


def save_results_csv(predictions, ground_truths, save_path):
    """Save detailed results to CSV"""
    results = []
    
    for conf_thresh in [0.1, 0.25, 0.5, 0.75, 0.9]:
        p, r, f1 = calculate_metrics_at_threshold(predictions, ground_truths, conf_thresh)
        results.append({
            'Confidence': conf_thresh,
            'Precision': p,
            'Recall': r,
            'F1': f1
        })
    
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    print(f"\nSaved: {save_path}")
    print(df.to_string(index=False))


def main():
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_PATH}")
    
    # --- 1. สร้างโฟลเดอร์สำหรับเก็บผลลัพธ์ ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Results will be saved to: {os.path.abspath(OUTPUT_DIR)}")
    # ----------------------------------------
    
    model = load_model(MODEL_PATH, NUM_CLASSES, DEVICE)
    
    transforms = Compose([Resize(IMG_SIZE), ToTensor()])
    
    val_dataset = CocoDetectionDataset(
        root=os.path.join(DATA_ROOT, "valid"),
        ann_file=os.path.join(DATA_ROOT, "valid", "_annotations.coco.json"),
        transforms=transforms
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    print(f"\nEvaluating on {len(val_dataset)} validation images...")
    
    predictions, ground_truths = evaluate_model(
        model, val_loader, DEVICE, 
        conf_threshold=0.001,
        iou_threshold=IOU_THRESHOLD
    )
    
    print(f"\nTotal predictions: {len(predictions)}")
    print(f"Total ground truths: {len(ground_truths)}")
    
    print("\nGenerating evaluation plots...")
    
    # --- 2. แก้ไข path ให้บันทึกลงในโฟลเดอร์ที่สร้าง ---
    ap = plot_pr_curve(predictions, ground_truths, os.path.join(OUTPUT_DIR, 'BoxP_curve.png'))
    best_f1, best_conf = plot_f1_curve(predictions, ground_truths, os.path.join(OUTPUT_DIR, 'BoxF1_curve.png'))
    plot_recall_curve(predictions, ground_truths, os.path.join(OUTPUT_DIR, 'BoxR_curve.png'))
    plot_precision_curve(predictions, ground_truths, os.path.join(OUTPUT_DIR, 'BoxPR_curve.png'))
    plot_confusion_matrix(predictions, ground_truths, CLASS_NAMES, os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    save_results_csv(predictions, ground_truths, os.path.join(OUTPUT_DIR, 'results.csv'))
    # ----------------------------------------------------
    
    print("\n=== Final Metrics ===")
    print(f"Average Precision (AP): {ap:.3f}")
    print(f"Best F1 Score: {best_f1:.3f} @ confidence {best_conf:.2f}")
    
    p, r, f1 = calculate_metrics_at_threshold(predictions, ground_truths, 0.5)
    print(f"\nMetrics @ confidence 0.5:")
    print(f"  Precision: {p:.3f}")
    print(f"  Recall: {r:.3f}")
    print(f"  F1: {f1:.3f}")


if __name__ == "__main__":
    main()