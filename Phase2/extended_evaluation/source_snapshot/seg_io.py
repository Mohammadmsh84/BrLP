"""Official SynthSeg preprocessing, model export and postprocessing in the Python 3.8 environment."""

from pathlib import Path
import numpy as np, sys, os, json

C = Path(os.environ["SEG_WORK"])
S = Path(__file__).resolve().parent / "SynthSeg"
sys.path.insert(0, str(S))
from SynthSeg.predict_synthseg import preprocess, postprocess, build_model
from ext.lab2im import utils
import tensorflow as tf

tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(2)
labels = np.unique(
    np.load(S / "data/labels_classes_priors/synthseg_segmentation_labels_2.0.npy")
)
assert len(labels) == 33
op = sys.argv[1]
folder = Path(sys.argv[2])
img, aff, header, res, shape, pad, crop = preprocess(
    str(folder / "prediction.nii.gz"), ct=False, min_pad=128
)
print("Full volume", img.shape)
if op == "export":
    import keras.backend as K

    net = build_model(
        str(S / "models/synthseg_2.0.h5"),
        None,
        None,
        224,
        labels,
        None,
        None,
        None,
        0.5,
        None,
        False,
        False,
        False,
    )
    w = {
        layer.name + "_" + str(i): a
        for layer in net.layers
        for i, a in enumerate(layer.get_weights())
    }
    from ext.lab2im.edit_tensors import gaussian_kernel

    w["blur"] = gaussian_kernel([0.5, 0.5, 0.5], separable=False).numpy().squeeze()
    assert w["blur"].shape == (3, 3, 3)
    np.savez(C / "seg_weights.npz", **w)
    patches = []
    for offset in [(0, 0, 0), (17, 35, 8)]:
        a, b, c = [k // 2 - 16 + j for k, j in zip(img.shape[1:4], offset)]
        patches.append(img[:, a : a + 32, b : b + 32, c : c + 32, :].astype("float32"))
    reference = np.concatenate([net.predict(p) for p in patches])
    np.savez(C / "seg_check.npz", images=np.concatenate(patches), probs=reference)
    print("Original TF reference", reference.shape)
elif op == "pre":
    np.save(C / "seg_input.npy", img.astype("float32"))
elif op == "post":
    post = np.load(C / "seg_output.npy", mmap_mode="c")
    assert tuple(post.shape[1:4]) == tuple(img.shape[1:4])
    seg, _, _ = postprocess(
        post, None, shape, pad, crop, labels, None, aff, res, True, None, False
    )
    utils.save_volume(seg, aff, header, sys.argv[3], dtype="int32")
else:
    raise ValueError(op)
