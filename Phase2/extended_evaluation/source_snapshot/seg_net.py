"""Float32 CPU execution of the SynthSeg 2.0 standard fast network. No spatial crop."""

from pathlib import Path
import sys, os, json, numpy as np, torch
import torch.nn.functional as F

C = Path(os.environ["SEG_WORK"])
R = C
torch.set_num_threads(min(int(os.environ.get("SEG_THREADS", "6")), os.cpu_count() or 2))
torch.set_grad_enabled(False)
fmt = torch.channels_last_3d
with np.load(C / "seg_weights.npz") as pack:
    w = {k: torch.from_numpy(pack[k].copy()) for k in pack.files}


def conv(x, name, act=True):
    weight = (
        w["unet_" + name + "_0"].permute(4, 3, 0, 1, 2).contiguous(memory_format=fmt)
    )
    bias = w["unet_" + name + "_1"]
    result = F.conv3d(x, weight, bias, padding=weight.shape[-1] // 2)
    return F.elu(result, inplace=True) if act else result


def bn(x, name):
    g, b, m, v = [w["unet_bn_" + name + "_" + str(i)] for i in range(4)]
    return F.batch_norm(x, m, v, g, b, training=False, eps=0.001)


def up_first(x, skip, level):
    # Chunk only this convolution. Carry a halo of one original (two upsampled)
    # slices on each interior boundary, matching the whole-volume convolution.
    z = x.shape[2]
    y = torch.empty_like(skip, memory_format=fmt)
    for a in range(0, z, 8):
        b = min(a + 8, z)
        first, last = max(0, a - 1), min(z, b + 1)
        up = F.interpolate(x[:, :, first:last], scale_factor=2, mode="nearest")
        merged = torch.cat([skip[:, :, 2 * first : 2 * last], up], dim=1).contiguous(
            memory_format=fmt
        )
        v = conv(merged, "conv_uparm_" + str(level) + "_0")
        y[:, :, 2 * a : 2 * b] = v[:, :, 2 * (a - first) : 2 * (b - first)]
    return y


def network(array):
    x = torch.from_numpy(array).permute(0, 4, 1, 2, 3).contiguous(memory_format=fmt)
    skip = []
    for i in range(5):
        for k in range(2):
            x = conv(x, f"conv_downarm_{i}_{k}")
        if i < 4:
            skip.append(x)  # skip branches are taken before batch normalization
        x = bn(x, f"down_{i}")
        if i < 4:
            x = F.max_pool3d(x, 2)
    for i in range(4):
        x = up_first(x, skip.pop(), i + 5)
        x = conv(x, f"conv_uparm_{i + 5}_1")
        x = bn(x, f"up_{i}")
    x = conv(x, "likelihood", act=False)
    x = x.permute(0, 2, 3, 4, 1).contiguous().softmax(-1).permute(0, 4, 1, 2, 3)
    kernel = (
        w["blur"][None, None]
        .repeat(x.shape[1], 1, 1, 1, 1)
        .contiguous(memory_format=fmt)
    )
    x = F.conv3d(x, kernel, padding=1, groups=x.shape[1])
    return x.permute(0, 2, 3, 4, 1).contiguous().numpy()


if sys.argv[1] == "check":
    with np.load(C / "seg_check.npz") as z:
        ref = z["probs"]
        test = network(z["images"])
    diff = np.abs(test - ref)
    agreement = (test.argmax(-1) == ref.argmax(-1)).mean()
    result = dict(
        patches=list(test.shape),
        network="SynthSeg 2.0 fast",
        reference="Keras TensorFlow CPU",
        candidate="PyTorch CPU full receptive field",
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        hard_label_agreement=float(agreement),
    )
    print(result)
    assert diff.max() < 0.001 and diff.mean() < 1e-5 and agreement > 0.999
    (R / "segmentation_check.json").write_text(json.dumps(result, indent=2))
else:
    y = network(np.load(C / "seg_input.npy"))
    assert np.isfinite(y).all()
    np.save(C / "seg_output.npy", y)
