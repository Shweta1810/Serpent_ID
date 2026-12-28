"""Optional ONNX export for the trained MobileNetV4 model.
Install ONNX first: pip install onnx
Run: python export_edge_model.py
"""
import json
from pathlib import Path
import torch
import timm
ROOT=Path(__file__).parent
labels=json.loads((ROOT/"models/class_labels.json").read_text(encoding="utf-8"))
model=timm.create_model("mobilenetv4_conv_medium.e500_r256_in1k",pretrained=False,num_classes=len(labels))
model.load_state_dict(torch.load(ROOT/"models/mobilenetv4_snake.pth",map_location="cpu",weights_only=True))
model.eval()
example=torch.randn(1,3,256,256)
out=ROOT/"models"/"serpentid_mobilenetv4.onnx"
torch.onnx.export(model,example,str(out),input_names=["image"],output_names=["logits"],
                  dynamic_axes={"image":{0:"batch"},"logits":{0:"batch"}},opset_version=17)
print(f"Exported {out}")
