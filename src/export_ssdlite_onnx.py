# export_ssdlite_fixed.py
# Export SSDLite - matches training architecture exactly

import torch
import torch.nn as nn
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
import argparse
import onnx

# ===== CONFIG =====
MODEL_PATH = "ssdlite_best.pth"
NUM_CLASSES = 2
OUTPUT_PATH = "ssdlite1280_raw.onnx"
INPUT_SIZE = 1280


class SSDLiteExport(nn.Module):
    """SSDLite for ONNX export"""
    def __init__(self, backbone, head, num_classes):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.num_classes = num_classes
        
    def forward(self, x):
        features = self.backbone(x)
        
        bbox_list = []
        cls_list = []
        
        for i, feat in enumerate(features.values()):
            bbox = self.head.regression_head.module_list[i](feat)
            cls = self.head.classification_head.module_list[i](feat)
            
            B = bbox.shape[0]
            bbox_list.append(bbox.permute(0, 2, 3, 1).reshape(B, -1, 4))
            cls_list.append(cls.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes))
        
        return torch.cat(bbox_list, dim=1), torch.cat(cls_list, dim=1)


def load_model(model_path, num_classes):
    """Load model with SAME architecture as training"""
    print(f"Loading: {model_path}")
    
    # IMPORTANT: Use weights="DEFAULT" same as training script!
    model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    
    # Get architecture info from loaded model
    in_channels = [672, 480, 512, 256, 256, 128]
    num_anchors = model.anchor_generator.num_anchors_per_location()
    
    # Replace classification head (same as training)
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=nn.BatchNorm2d
    )
    
    # Load checkpoint
    ckpt = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
        print(f"  Epoch: {ckpt.get('epoch', 'N/A')}, Loss: {ckpt.get('loss', 'N/A'):.4f}" if 'loss' in ckpt else "")
    else:
        state_dict = ckpt
    
    model.load_state_dict(state_dict)
    model.eval()
    
    print("✓ Model loaded successfully!")
    return model


def export_onnx(model, output_path, num_classes, input_size=320):
    """Export to ONNX"""
    export_model = SSDLiteExport(model.backbone, model.head, num_classes)
    export_model.eval()
    
    dummy = torch.randn(1, 3, input_size, input_size)
    
    with torch.no_grad():
        bbox, cls = export_model(dummy)
        print(f"\nOutput shapes:")
        print(f"  bbox_regression: {bbox.shape}")
        print(f"  cls_logits: {cls.shape}")
        print(f"  Anchors: {bbox.shape[1]}")
    
    print(f"\nExporting to {output_path}...")
    torch.onnx.export(
        export_model,
        dummy,
        output_path,
        input_names=['input'],
        output_names=['bbox_regression', 'cls_logits'],
        opset_version=11,
        do_constant_folding=True
    )
    
    # Verify
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX valid")
    
    # Test runtime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path)
        outs = sess.run(None, {"input": dummy.numpy()})
        print(f"✓ ONNX Runtime OK - bbox:{outs[0].shape}, cls:{outs[1].shape}")
    except:
        pass
    
    return bbox.shape[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=MODEL_PATH)
    parser.add_argument('--num-classes', type=int, default=NUM_CLASSES)
    parser.add_argument('--output', default=OUTPUT_PATH)
    parser.add_argument('--size', type=int, default=INPUT_SIZE)
    args = parser.parse_args()
    
    print("="*50)
    print("SSDLite ONNX Export (Fixed)")
    print("="*50)
    
    model = load_model(args.weights, args.num_classes)
    num_anchors = export_onnx(model, args.output, args.num_classes, args.size)
    
    print("\n" + "="*50)
    print(f"✓ Exported: {args.output}")
    print(f"  Input: [1, 3, {args.size}, {args.size}]")
    print(f"  Anchors: {num_anchors}")
    print("="*50)


if __name__ == "__main__":
    main()