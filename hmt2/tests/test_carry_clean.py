import torch
from hmt2.backbone import load_backbone
from hmt2.state import StateCarrier
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.bfloat16).cuda().eval()
car = StateCarrier(bb); layer = car.layers[0]
x = torch.randn(1, 1000, bb.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.5
P = torch.randn(1, 8, bb.hidden_size, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    o1 = {}; layer(x, hmt_state_in={}, hmt_state_out=o1)
    o2 = {}; wm = torch.ones(1, 1016, device="cuda", dtype=torch.bfloat16); wm[:, :8] = 0; wm[:, -8:] = 0
    layer(torch.cat([P, x, P], 1), hmt_state_in={}, hmt_state_out=o2, hmt_write_mask=wm, hmt_tail=8)
    r = lambda a, b: ((a.float() - b.float()).abs().mean() / b.float().abs().mean()).item()
    print("state with read-only memory tokens vs without: rec", r(o2[layer.layer_idx][1], o1[layer.layer_idx][1]),
          "conv", r(o2[layer.layer_idx][0], o1[layer.layer_idx][0]))
