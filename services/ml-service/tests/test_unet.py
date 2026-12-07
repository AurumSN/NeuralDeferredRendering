"""U-Net test: shapes, arbitrary sizes, receptive field (shadow context), training, registry round trip.
Run from the repository root:  python services/ml-service/tests/test_unet.py   (CPU is enough)"""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ml-service"))

from app.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from app.datasets import CachedFrames  # noqa: E402
from app.features import GROUPS, num_channels  # noqa: E402
from app.nets import ARCHITECTURES, build_model, count_parameters, new_model  # noqa: E402
from app.training import evaluate, train  # noqa: E402


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True

    raise AssertionError(f"did not raise {exc.__name__}")


assert "unet" in ARCHITECTURES
cin = num_channels(GROUPS, 4)

# shapes: any size, including ones not divisible by 2^depth; output in (0, 1)
for hybrid in (True, False):
    net = build_model("unet", cin, {"base": 8, "depth": 3, "context": 8, "hybrid": hybrid, "hidden": 16})
    for hw in ((32, 32), (37, 45), (8, 8), (1, 1)):
        out = net(torch.rand(2, cin, *hw))
        assert out.shape == (2, 3) + hw and 0 <= out.min() and out.max() <= 1, (hybrid, hw)

for bad in ({"depth": 0}, {"depth": 6}, {"base": 2}, {"head_layers": 0}):
    raises(ValueError, build_model, "unet", cin, bad)

raises(TypeError, build_model, "unet", cin, {"nope": 1})

# context: a change far from a pixel (within the receptive field) changes it for the U-Net, never for the MLP
x = torch.rand(1, cin, 32, 32)
x2 = x.clone()
x2[:, :, :, 20:] += 1.0                                            # modify the right part of the image

torch.manual_seed(0)
mlp = build_model("mlp", cin, {"hidden": 16, "layers": 3}).eval()
unet = build_model("unet", cin, {"base": 8, "depth": 3, "context": 8, "hidden": 16}).eval()

assert unet.to_context.weight.abs().sum() == 0                  # hybrid starts as a plain MLP (context switched off)
torch.nn.init.normal_(unet.to_context.weight, std=0.5)              # as if the context had been learned

with torch.no_grad():
    d_mlp = (mlp(x) - mlp(x2))[..., :8].abs().max().item()
    d_unet = (unet(x) - unet(x2))[..., :8].abs().max().item()

assert d_mlp == 0.0 and d_unet > 0.0, (d_mlp, d_unet)              # left columns see the right side only through U

# training on real generated frames; checkpoint round trip
tmp = Path(tempfile.mkdtemp())
gen = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), "--out", str(tmp / "d"),
                      "--scenes", "4", "--frames-per-scene", "2", "--size", "30", "--preview", ""],
                     capture_output=True, text=True)

if gen.returncode != 0:
    sys.exit(f"generate_dataset.py failed:\n{gen.stdout}\n{gen.stderr}")

paths = sorted((tmp / "d").rglob("*.npz"))
ds = CachedFrames(paths, GROUPS, 4)                                # 30 is not divisible by 8
torch.manual_seed(0)
model, spec = new_model("unet", GROUPS, 4, {"base": 8, "depth": 2, "context": 8, "hidden": 16})
res = train(model, ds, ds, epochs=4, batch_size=4, lr=3e-3, device="cpu", seed=0)
h = res["history"]
assert len(h) == 4 and h[-1]["train_loss"] < h[0]["train_loss"], [r["train_loss"] for r in h]

with torch.no_grad():
    out = model.eval()(ds.x[:2])

assert out.std() > 1e-3 and out.mean() > 1e-3, "output collapsed to a constant (dead ReLU / saturated sigmoid)"
before = evaluate(model, ds, 4, "cpu")
save_checkpoint(tmp / "m.pt", model, spec)
loaded, spec2, _ = load_checkpoint(tmp / "m.pt")
after = evaluate(loaded, ds, 4, "cpu")
assert spec2["arch"] == "unet" and abs(before["psnr"] - after["psnr"]) < 1e-4
assert count_parameters(loaded) == count_parameters(model)

print("U-Net parameters:", count_parameters(model))
print("ALL OK")
