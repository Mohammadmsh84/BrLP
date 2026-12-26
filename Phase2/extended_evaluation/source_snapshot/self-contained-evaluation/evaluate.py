import json
import argparse

import numpy as np
import nibabel as nib
from nibabel import processing
from skimage.metrics import structural_similarity
from tabulate import tabulate


REGIONS = [ "hippocampus", "amygdala", "lateral_ventricle", "thalamus", "csf" ]


def nib_ssim(mri_a, mri_b):
    """
    Compute the structural similarity between two scans.
    """
    arr_a = mri_a.get_fdata()
    arr_b = mri_b.get_fdata()
    arr_a = (arr_a - arr_a.min()) / (arr_a.max() - arr_a.min())
    arr_b = (arr_b - arr_b.min()) / (arr_b.max() - arr_b.min())
    return structural_similarity(arr_a, arr_b, data_range=1)


def nib_mse(mri_a, mri_b):
    """
    Compute the MSE between two scans.
    """
    arr_a = mri_a.get_fdata()
    arr_b = mri_b.get_fdata()
    arr_a = (arr_a - arr_a.min()) / (arr_a.max() - arr_a.min())
    arr_b = (arr_b - arr_b.min()) / (arr_b.max() - arr_b.min())
    return np.mean((arr_a  - arr_b) ** 2)


def compute_quant_metrics(pred_mri, true_mri):
    """
    Compute quantitative metrics (SSIM, MSE)
    """
    ssim = nib_ssim(pred_mri, true_mri)
    mse  = nib_mse(pred_mri, true_mri)
    return {'ssim': round(ssim, 3), 'mse': round(mse, 3) }


def percnorm_nifti(mri, lperc=5, uperc=99.5):
    """
    Remove outlier intensities from a brain component,
    similar to Tukey's fences method.
    """
    arr = mri.get_fdata()
    upperbound = np.percentile(arr, uperc)
    lowerbound = np.percentile(arr, lperc)
    arr[arr > upperbound] = upperbound
    arr[arr < lowerbound] = lowerbound
    return nib.Nifti1Image(arr, mri.affine, mri.header)


def nib_align(source, target):
    """
    Align source MRI space to target MRI space.
    """
    return processing.resample_from_to(source, target, mode='constant', cval=source.get_fdata().min())


def measure_synthseg(segm_path, code_map):
    """
    Measure synthseg segmentation and return just
    coarse regions of interest.
    """
    segm = nib.load(segm_path).get_fdata().round()

    full_regions = set()
    regions_names = [ r for r in code_map.values() if 'background' not in r ]

    for region in regions_names:
        full_regions.add( region.replace('left_', '').replace('right_', '') )
    
    record = {}
    for region in full_regions: 
        if region in REGIONS: record[region] = 0
    
    record['head_size'] = (segm > 0).sum() 
    for code, region in code_map.items():
        fregion = region.replace('left_', '').replace('right_', '')
        if fregion in REGIONS:
            record[fregion] += (segm == code).sum()
    return record


def compute_volumes_errors(pred_segm_path, true_segm_path, code_map):
    """
    Compute volume errors
    """
    pred_record = measure_synthseg(pred_segm_path, code_map)
    true_record = measure_synthseg(true_segm_path, code_map)
    outp_record = {}
    for region in REGIONS:
        true_v = true_record[region] / true_record['head_size']
        pred_v = pred_record[region] / pred_record['head_size']
        outp_record[f'{region}'] = round(np.abs(true_v - pred_v) * 100, 4)
    return outp_record


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--true_mri",         type=str, required=True, help="Path to ground-truth MRI")
    parser.add_argument("--pred_mri",         type=str, required=True, help="Path to predicted MRI")
    parser.add_argument("--true_segm",        type=str, required=True, help="Path to SynthSeg segmentation of GT MRI")
    parser.add_argument("--pred_segm",        type=str, required=True, help="Path to SynthSeg segmentation of predicted MRI")
    parser.add_argument("--synthseg_codemap", type=str, required=True, help="Path to `synthseg_code_map.json`")
    args = parser.parse_args()

    code_map = json.load(open(args.synthseg_codemap, 'r'))
    code_map = { int(k):v for k, v in code_map.items() }

    pred_mri = nib.load(args.pred_mri)
    true_mri = nib.load(args.true_mri)
    true_mri = nib_align(true_mri, pred_mri)
    
    # remove the outlier intensities
    true_mri = percnorm_nifti(true_mri)
    pred_mri = percnorm_nifti(pred_mri)

    metrics_d = compute_quant_metrics(pred_mri, true_mri) \
              | compute_volumes_errors(args.pred_segm, args.true_segm, code_map)
               
    data = [ (k , v) for k, v in metrics_d.items() ]
    print(tabulate(data, headers=['metric', 'value']))