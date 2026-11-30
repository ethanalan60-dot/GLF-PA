import os,sys,torch
from pathlib import Path
MODEL_REPO=Path(os.environ.get("DINOV2_SOURCE","weights/dinov2"))
WEIGHTS=Path(os.environ.get("DINOV2_WEIGHTS","weights/dinov2_vitl14_timm.safetensors"))
def encoder():
 if not (MODEL_REPO/'dinov2/hub/backbones.py').is_file() or not WEIGHTS.is_file():raise FileNotFoundError('找不到本机 DINOv2 官方源码或预训练权重')
 sys.path.insert(0,str(MODEL_REPO));from dinov2.hub.backbones import dinov2_vitl14
 from safetensors.torch import load_file
 model=dinov2_vitl14(pretrained=False);state=load_file(str(WEIGHTS),device='cpu');state.setdefault('mask_token',torch.zeros_like(model.mask_token));model.load_state_dict(state,strict=True);model.eval().requires_grad_(False);return model.cuda()
