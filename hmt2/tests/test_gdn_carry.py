import torch
from hmt2.backbone import load_backbone
from hmt2.state import StateCarrier
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.bfloat16).cuda().eval()
car = StateCarrier(bb)
layer = car.layers[0]
x = torch.randn(1, 3000, bb.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.5
with torch.no_grad():
    ref = layer._hmt_orig_forward(x)
    st_out = {}
    full = layer(x, hmt_state_in={}, hmt_state_out=st_out)
    print("patched vs original (no state) rel err", ((full - ref).float().abs().mean() / ref.float().abs().mean()).item())
    o1 = {}
    a = layer(x[:, :1300], hmt_state_in={}, hmt_state_out=o1)
    o2 = {}
    b = layer(x[:, 1300:], hmt_state_in=o1, hmt_state_out=o2)
    split = torch.cat([a, b], 1)
    print("split-with-carry vs full rel err", ((split - ref).float().abs().mean() / ref.float().abs().mean()).item(),
          " second part:", ((b - ref[:, 1300:]).float().abs().mean() / ref[:, 1300:].float().abs().mean()).item())
