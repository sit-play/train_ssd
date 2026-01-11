# export_ssd_onnx.py
# Export SSD model to ONNX for AX650 deployment

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDClassificationHead
import argparse
import onnx
import numpy as np

# ===== CONFIG =====
MODEL_PATH = "ssd300_best.pth"
NUM_CLASSES = 5
OUTPUT_PATH = "ssd300_raw.onnx"
INPUT_SIZE = 300


class SSDBackboneOnly(nn.Module):
    """
    SSD backbone + head without NMS
    Outputs raw bbox_regression and cls_logits
    """
    def __init__(self, ssd_model):
        super().__init__()
        self.backbone = ssd_model.backbone
        self.head = ssd_model.head
        
    def forward(self, x):
        # Get features from backbone
        features = self.backbone(x)
        
        # Get head outputs
        bbox_regression = []
        cls_logits = []
        
        feature_list = list(features.values())
        
        for i, feature in enumerate(feature_list):
            # Regression head
            bbox_pred = self.head.regression_head.module_list[i](feature)
            # Classification head  
            cls_pred = self.head.classification_head.module_list[i](feature)
            
            # Reshape: [B, C, H, W] -> [B, H*W*num_anchors, 4 or num_classes]
            B = bbox_pred.shape[0]
            bbox_regression.append(bbox_pred.permute(0, 2, 3, 1).reshape(B, -1, 4))
            cls_logits.append(cls_pred.permute(0, 2, 3, 1).reshape(B, -1, self.head.classification_head.num_columns))
        
        # Concatenate all scales
        bbox_regression = torch.cat(bbox_regression, dim=1)  # [B, 8732, 4]
        cls_logits = torch.cat(cls_logits, dim=1)  # [B, 8732, num_classes]
        
        return bbox_regression, cls_logits


def load_model(model_path, num_classes, device='cpu'):
    """Load trained SSD model"""
    model = ssd300_vgg16(weights=None)
    
    # Modify head for custom classes
    in_channels = [512, 1024, 512, 256, 256, 256]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes
    )
    
    # Load weights
    state_dict = torch.load(model_path, map_location=device)
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict)
    
    model.eval()
    return model


def export_onnx(model, output_path, input_size=300):
    """Export model to ONNX"""
    # Wrap model
    export_model = SSDBackboneOnly(model)
    export_model.eval()
    
    # Dummy input
    dummy_input = torch.randn(1, 3, input_size, input_size)
    
    # Test forward pass
    with torch.no_grad():
        bbox_out, cls_out = export_model(dummy_input)
        print(f"bbox_regression shape: {bbox_out.shape}")  # [1, 8732, 4]
        print(f"cls_logits shape: {cls_out.shape}")  # [1, 8732, num_classes]
    
    # Export
    print(f"\nExporting to {output_path}...")
    torch.onnx.export(
        export_model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['bbox_regression', 'cls_logits'],
        dynamic_axes={
            'input': {0: 'batch'},
            'bbox_regression': {0: 'batch'},
            'cls_logits': {0: 'batch'}
        },
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"✓ Exported to {output_path}")
    
    # Verify
    verify_onnx(output_path, dummy_input)


def verify_onnx(onnx_path, dummy_input):
    """Verify ONNX model"""
    print("\nVerifying ONNX model...")
    
    # Check model
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print("✓ ONNX model is valid")
    
    # Print info
    print("\nModel inputs:")
    for inp in model.graph.input:
        print(f"  {inp.name}: {[d.dim_value for d in inp.type.tensor_type.shape.dim]}")
    
    print("\nModel outputs:")
    for out in model.graph.output:
        print(f"  {out.name}: {[d.dim_value for d in out.type.tensor_type.shape.dim]}")
    
    # Test with ONNX Runtime
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path)
        
        inputs = {session.get_inputs()[0].name: dummy_input.numpy()}
        outputs = session.run(None, inputs)
        
        print("\nONNX Runtime test:")
        print(f"  bbox_regression: {outputs[0].shape}")
        print(f"  cls_logits: {outputs[1].shape}")
        print("✓ ONNX Runtime inference successful")
        
    except ImportError:
        print("(onnxruntime not installed, skipping runtime test)")


def main():
    parser = argparse.ArgumentParser(description='Export SSD to ONNX')
    parser.add_argument('--weights', type=str, default=MODEL_PATH, help='Model weights path')
    parser.add_argument('--num-classes', type=int, default=NUM_CLASSES, help='Number of classes')
    parser.add_argument('--output', type=str, default=OUTPUT_PATH, help='Output ONNX path')
    parser.add_argument('--size', type=int, default=INPUT_SIZE, help='Input size')
    args = parser.parse_args()
    
    print(f"Loading weights from: {args.weights}")
    print(f"Num classes: {args.num_classes}")
    print(f"Output: {args.output}")
    
    # Load model
    model = load_model(args.weights, args.num_classes)
    
    # Export
    export_onnx(model, args.output, args.size)
    
    print("\n" + "="*50)
    print("Next steps for AX650 deployment:")
    print("1. Create calibration dataset:")
    print("   cd dataset/blight_only.v2i.coco/train")
    print("   ls *.jpg | head -100 | tar -cvf calibration.tar -T -")
    print("\n2. Compile with Pulsar2:")
    print("   pulsar2 build --input ssd300_raw.onnx --config config.json --output_dir ./output")
    print("="*50)


if __name__ == "__main__":
    main()