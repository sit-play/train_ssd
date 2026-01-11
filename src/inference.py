# inference.py
# Simple SSD Inference Script for Leaf Blight Detection

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDClassificationHead
import cv2
import numpy as np
from PIL import Image
import argparse
import os

# ===== CONFIG =====
MODEL_PATH = "ssd300_best.pth"
NUM_CLASSES = 5  # 3 classes + 1 background
CONF_THRESHOLD = 0.3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "background",
    "unkown",
    "disease_leaf_blight",
    "leaf_stage_mature",
    "leaf_stage_young"
]

CLASS_COLORS = [
    (0, 0, 0),       # background
    (128, 128, 128),
    (0, 255, 255),   # disease_leaf_blight - yellow
    (0, 0, 255),     # leaf_stage_mature - red
    (255, 0, 0),     # leaf_stage_young - blue
]
# ==================


def load_model(model_path, num_classes, device):
    """Load trained SSD model"""
    model = ssd300_vgg16(weights=None)
    
    in_channels = [512, 1024, 512, 256, 256, 256]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes
    )
    
    state_dict = torch.load(model_path, map_location=device)
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    
    print(f"Model loaded: {model_path}")
    print(f"Device: {device}")
    return model


@torch.no_grad()
def detect_image(model, image_path, conf_threshold=0.3):
    """Run detection on single image"""
    # Load and preprocess
    img = Image.open(image_path).convert("RGB")
    img_tensor = torchvision.transforms.ToTensor()(img)
    img_tensor = img_tensor.to(DEVICE)
    
    # Inference
    outputs = model([img_tensor])
    
    # Get results
    boxes = outputs[0]['boxes'].cpu().numpy()
    labels = outputs[0]['labels'].cpu().numpy()
    scores = outputs[0]['scores'].cpu().numpy()
    
    # Filter by confidence
    mask = scores >= conf_threshold
    return boxes[mask], labels[mask], scores[mask]


def draw_results(image, boxes, labels, scores):
    """Draw detection boxes on image"""
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.astype(int)
        color = CLASS_COLORS[label]
        
        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        text = f"{CLASS_NAMES[label]}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(image, text, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return image


def inference_image(model, image_path, output_path=None, conf_threshold=0.3):
    """Process single image"""
    print(f"\nProcessing: {image_path}")
    
    # Detect
    boxes, labels, scores = detect_image(model, image_path, conf_threshold)
    
    # Print results
    print(f"Found {len(boxes)} objects:")
    for box, label, score in zip(boxes, labels, scores):
        print(f"  {CLASS_NAMES[label]}: {score:.3f} at [{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]")
    
    # Draw and save/show
    image = cv2.imread(image_path)
    result = draw_results(image, boxes, labels, scores)
    
    if output_path:
        cv2.imwrite(output_path, result)
        print(f"Saved: {output_path}")
    else:
        cv2.imshow("Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return boxes, labels, scores


def inference_camera(model, camera_id=0, conf_threshold=0.3):
    """Real-time camera inference"""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Cannot open camera {camera_id}")
        return
    
    print(f"Camera {camera_id} opened. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save temp and detect
        temp_path = "/tmp/temp_frame.jpg"
        cv2.imwrite(temp_path, frame)
        boxes, labels, scores = detect_image(model, temp_path, conf_threshold)
        
        # Draw
        result = draw_results(frame, boxes, labels, scores)
        
        # Show FPS
        cv2.putText(result, f"Objects: {len(boxes)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("SSD Detection", result)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def inference_folder(model, folder_path, output_folder=None, conf_threshold=0.3):
    """Process all images in folder"""
    import glob
    
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    
    images = glob.glob(os.path.join(folder_path, "*.jpg")) + \
             glob.glob(os.path.join(folder_path, "*.png"))
    
    print(f"Found {len(images)} images in {folder_path}")
    
    total_objects = 0
    for img_path in images:
        if output_folder:
            output_path = os.path.join(output_folder, os.path.basename(img_path))
        else:
            output_path = None
        
        boxes, _, _ = inference_image(model, img_path, output_path, conf_threshold)
        total_objects += len(boxes)
    
    print(f"\nTotal: {total_objects} objects in {len(images)} images")


def main():
    parser = argparse.ArgumentParser(description='SSD Inference')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='Model path')
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--folder', type=str, help='Folder with images')
    parser.add_argument('--camera', type=int, default=None, help='Camera ID')
    parser.add_argument('--output', type=str, help='Output path/folder')
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD, help='Confidence threshold')
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model, NUM_CLASSES, DEVICE)
    
    if args.image:
        inference_image(model, args.image, args.output, args.conf)
    
    elif args.folder:
        inference_folder(model, args.folder, args.output, args.conf)
    
    elif args.camera is not None:
        inference_camera(model, args.camera, args.conf)
    
    else:
        print("Usage:")
        print("  python inference.py --image test.jpg")
        print("  python inference.py --image test.jpg --output result.jpg")
        print("  python inference.py --folder ./images --output ./results")
        print("  python inference.py --camera 0")


if __name__ == "__main__":
    main()