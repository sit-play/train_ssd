# inference.py
# Enhanced SSD Inference Script with Video Support

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDClassificationHead
import cv2
import numpy as np
from PIL import Image
import argparse
import os
import time

# ===== CONFIG =====
MODEL_PATH = "ssd300_best.pth"
NUM_CLASSES = 2  # 3 classes + 1 background
CONF_THRESHOLD = 0.3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "background",
    "disease_leaf_blight"
]

CLASS_COLORS = [
    (0, 0, 0),       # background
    (128, 128, 128),
]
# ==================

def load_model(model_path, num_classes, device):
    """Load trained SSDLite model - ใช้ function เดียวกับตอน train"""
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
    import torch.nn as nn
    
    # สร้างโมเดลเหมือนกับ function create_model() ในโค้ด training เป๊ะๆ
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")  # ใช้ weights="DEFAULT" เหมือนตอน train
    
    # Get anchor generator info
    in_channels = [672, 480, 512, 256, 256, 128]  # คัดลอกจากโค้ด training
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    # Replace classification head
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=nn.BatchNorm2d  # ใช้ nn.BatchNorm2d เหมือนโค้ด training
    )
    
    # โหลด weights
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    print(f"Model loaded: {model_path}")
    print(f"Architecture: SSDLite320 MobileNetV3-Large")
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


@torch.no_grad()
def detect_frame(model, frame, conf_threshold=0.3, nms_threshold=0.80):
    """Run detection on cv2 frame (BGR numpy array)"""
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_frame)
    img_tensor = torchvision.transforms.ToTensor()(img)
    img_tensor = img_tensor.to(DEVICE)
    
    model.head.nms_thresh = nms_threshold  # เปลี่ยน NMS IoU threshold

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


def inference_video(model, video_path, output_path=None, conf_threshold=0.3, show=True):
    """Process video file"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\nVideo: {video_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Setup video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Output: {output_path}")
    
    frame_count = 0
    total_objects = 0
    start_time = time.time()
    
    print("\nProcessing video... Press 'q' to stop")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect
        boxes, labels, scores = detect_frame(model, frame, conf_threshold)
        total_objects += len(boxes)
        
        # Draw results
        result = draw_results(frame.copy(), boxes, labels, scores)
        
        # Add info overlay
        elapsed = time.time() - start_time
        current_fps = frame_count / elapsed if elapsed > 0 else 0
        
        info_text = [
            f"Frame: {frame_count}/{total_frames}",
            f"FPS: {current_fps:.1f}",
            f"Objects: {len(boxes)}"
        ]
        
        y_offset = 30
        for text in info_text:
            cv2.putText(result, text, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 30
        
        # Write to output video
        if writer:
            writer.write(result)
        
        # Show
        if show:
            cv2.imshow("SSD Video Detection", result)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nStopped by user")
                break
        
        # Progress
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
    
    # Cleanup
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    
    # Summary
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    
    print("\n=== Summary ===")
    print(f"Processed: {frame_count} frames")
    print(f"Total objects: {total_objects}")
    print(f"Average FPS: {avg_fps:.1f}")
    print(f"Time: {elapsed:.1f}s")
    if output_path:
        print(f"Saved: {output_path}")


def inference_camera(model, camera_id=0, conf_threshold=0.3):
    """Real-time camera inference"""
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Cannot open camera {camera_id}")
        return
    
    print(f"Camera {camera_id} opened. Press 'q' to quit.")
    
    frame_count = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect
        boxes, labels, scores = detect_frame(model, frame, conf_threshold)
        
        # Draw
        result = draw_results(frame, boxes, labels, scores)
        
        # Show FPS and count
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        cv2.putText(result, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(result, f"Objects: {len(boxes)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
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
    parser = argparse.ArgumentParser(description='SSD Inference with Video Support')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='Model path')
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--video', type=str, help='Video file path')
    parser.add_argument('--folder', type=str, help='Folder with images')
    parser.add_argument('--camera', type=int, default=None, help='Camera ID')
    parser.add_argument('--output', type=str, help='Output path/folder/video')
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD, help='Confidence threshold')
    parser.add_argument('--no-show', action='store_true', help='Disable display window for video')
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model, NUM_CLASSES, DEVICE)
    
    if args.image:
        inference_image(model, args.image, args.output, args.conf)
    
    elif args.video:
        inference_video(model, args.video, args.output, args.conf, show=not args.no_show)
    
    elif args.folder:
        inference_folder(model, args.folder, args.output, args.conf)
    
    elif args.camera is not None:
        inference_camera(model, args.camera, args.conf)
    
    else:
        print("Usage:")
        print("  Image:  python inference.py --image test.jpg")
        print("  Video:  python inference.py --video input.mp4 --output output.mp4")
        print("  Folder: python inference.py --folder ./images --output ./results")
        print("  Camera: python inference.py --camera 0")


if __name__ == "__main__":
    main()