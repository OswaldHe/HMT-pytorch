"""How much memory does one checkpointed fla block retain after forward (i.e. held until backward)?
(A) plain call, (B) HMT carried-state call (hmt_state_in/out kwargs through the patched token mixer),
(C) = (B) but the whole block call made inside an explicit reentrant checkpoint (reference: nothing retained)."""
import sys, torch
from hmt2.backbone import load_backbone
from hmt2.state import StateCarrier

name = sys.argv[1]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 2600
bb = load_backbone(name, dtype=torch.float32, gradient_checkpointing=True)
bb.lm.cuda().train()
carrier = StateCarrier(bb)  # patches the token mixers (inactive unless hmt_state_* kwargs are passed)
blk = bb.decoder.layers[3]
print("block", type(blk).__name__, "gradient_checkpointing =", getattr(blk, "gradient_checkpointing", None))
D = bb.hidden_size


def run(kind):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    x = torch.randn(1, T, D, device="cuda", requires_grad=True)
    base = torch.cuda.memory_allocated()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if kind == "plain":
            out = blk(x)
            st = None
        else:
            st_out = {}
            kw = dict(hmt_state_in={}, hmt_state_out=st_out, hmt_write_mask=torch.ones(1, T, device="cuda"))
            if kind == "carry":
                out = blk(x, **kw)
            else:
                out = torch.utils.checkpoint.checkpoint(lambda h: blk(h, **kw)[0], x, use_reentrant=True)
            st = st_out
    h = out[0] if isinstance(out, tuple) else out
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base - h.numel() * h.element_size() - x.numel() * 4
    (h.float().pow(2).mean()).backward()
    print(f"{kind:8s} T={T}: retained after forward (excl. input/output) = {held / 2**20:8.1f} MiB", flush=True)
    del x, out, h, st


for k in ["plain", "carry", "reentrant"]:
    run(k)
