"""CPU checks for metric identities, volume convention and checkpoint validation."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
from evaluate import image_metrics, native_volumes
from download_weights import check_file

class EvaluationTests(unittest.TestCase):
    def test_identical_images(self):
        image=np.random.default_rng(42).random((12,12,12),dtype=np.float32)
        metrics=image_metrics(image,image,np.ones(image.shape,dtype=bool))
        self.assertAlmostEqual(metrics["mse"],0)
        self.assertAlmostEqual(metrics["ssim"],1)
        self.assertAlmostEqual(metrics["mse_brain_union"],0)
        self.assertAlmostEqual(metrics["ssim_brain_union"],1)

    def test_native_volume(self):
        label=np.array([[[17,53],[18,24]],[[4,43],[10,0]]],dtype=np.int16)
        image=nib.Nifti1Image(label,np.diag([2.,2.,2.,1.]))
        volumes,total=native_volumes(image)
        self.assertAlmostEqual(total,56)
        self.assertAlmostEqual(volumes["hippocampus"]["percent"],200/7)
        self.assertAlmostEqual(volumes["hippocampus"]["mm3"],16)

    def test_reject_html_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"controlnet.pth"
            p.write_text("<html>Sign in</html>")
            with self.assertRaises(ValueError):
                check_file(p)

if __name__=="__main__":
    unittest.main()
