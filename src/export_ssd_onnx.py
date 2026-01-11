import onnx
from onnx import helper, TensorProto

# Load model
model = onnx.load("ssd300_raw.onnx")

# Fix input shape to [1, 3, 300, 300]
for inp in model.graph.input:
    if inp.name == "input":
        inp.type.tensor_type.shape.dim[0].dim_value = 1
        inp.type.tensor_type.shape.dim[0].ClearField('dim_param')

# Fix output shapes
for out in model.graph.output:
    out.type.tensor_type.shape.dim[0].dim_value = 1
    out.type.tensor_type.shape.dim[0].ClearField('dim_param')

# Save
onnx.save(model, "ssd300_fixed.onnx")
print("Saved: ssd300_fixed.onnx")

# Verify
model = onnx.load("ssd300_fixed.onnx")
print("\nInput shape:", [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim])
print("Output shapes:")
for out in model.graph.output:
    print(f"  {out.name}: {[d.dim_value for d in out.type.tensor_type.shape.dim]}")
