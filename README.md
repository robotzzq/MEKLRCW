# Multi-Evidence Keypoint Localization for Robust Affine Medical Image Registration

Official PyTorch implementation of the paper:

> **Multi-Evidence Keypoint Localization for Robust Affine Medical Image Registration**  
> Zhiqun Zhao, Tu Li, Guangming Yang, Ling Song, and Wei Ma  
> *Pattern Recognition*

This repository provides training, inference, and evaluation code for a keypoint-based affine registration framework. The method improves correspondence reliability during both keypoint localization and affine matrix estimation, and is designed to remain robust under large initial misalignment.

![Overview of the proposed affine registration framework](assets/overview.png)

## Highlights

- **Multi-evidence keypoint localization.** Appearance features are complemented by intra-image spatial evidence and cross-image correspondence evidence before center-of-mass extraction.
- **Coordinate-Guided Feature Gating (CGFG).** Fourier coordinate embeddings modulate feature responses and reduce spatially ambiguous activations.
- **Cross-Branch Semantic Alignment (CBSA).** Bidirectional cross-attention between moving and fixed features encourages mutually consistent keypoints.
- **Group-Sparse Correspondence Weighting (GSCW).** Group-lasso regularization of keypoint channels produces a more discriminative correspondence-weight distribution for weighted least-squares affine estimation.
- **Coarse-to-fine affine refinement.** Incremental affine transformations are estimated at four resolutions and composed into a single global transform.

![Motivation of multi-evidence localization and correspondence weighting](assets/motivation.png)

## Method

Given a moving–fixed pair \((I^m, I^f)\), a weight-shared Siamese encoder–decoder extracts hierarchical features at \(128^3\), \(64^3\), \(32^3\), and \(16^3\). At each decoder level, CGFG injects coordinate information into the appearance features, a keypoint head predicts 32 response maps, and CBSA further modulates those maps at the \(16^3\) and \(32^3\) levels. Keypoint coordinates are obtained by a differentiable center-of-mass operation, and a \(4 \times 4\) affine matrix is estimated by weighted least squares. The final transform is the composition of the four incremental matrices.

![Coordinate-Guided Feature Gating and Cross-Branch Semantic Alignment](assets/cgfg-cbsa.png)

The training objective combines multi-level registration losses (MSE, NCC, and weakly supervised Dice) with GSCW regularization applied at the finest level:

\[
\mathcal{L}_{\mathrm{total}} = \sum_{l=1}^{4} \mathcal{L}^{\mathrm{reg}}_l + \lambda_{\mathrm{GSCW}} \mathcal{L}_{\mathrm{GSCW}}, \quad \lambda_{\mathrm{GSCW}} = 0.01.
\]

## Repository Structure

```text
.
├── train.py                      # Training entry point
├── test.py                       # Affine registration inference
├── eval.py                       # DSC / HD95 and intensity metrics
├── trikeymorph.py                # Network: CGFG, CBSA, keypoints, affine solver
├── layers/                       # Encoder/decoder blocks, positional encoding, CoM
├── losses/                       # Registration losses and GSCW regularization
├── metrics/                      # Dice, Hausdorff distance, intensity metrics
├── spatial_transform/            # Random affine augmentation
├── utils/                        # Data pairing, logging, seeding
├── experiments/
│   ├── template/                 # OASIS-1 → MNI152 template registration
│   └── atlas/                    # OASIS-1 inter-subject atlas registration
├── assets/                       # Figures used in this README
└── requirements.txt
```

The implementation class is named `TriKeyMorph` in the source code.

## Installation

The code was developed with Python 3.10+, PyTorch, and MONAI. An NVIDIA GPU is recommended.

```bash
git clone <repository-url>
cd MEKLRCW

conda create -n meklrcw python=3.10 -y
conda activate meklrcw

# Install a CUDA build of PyTorch that matches your driver, for example:
# pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Data Preparation

The paper evaluates two brain MRI datasets:

| Dataset | Preprocessing | Split used in the paper |
| --- | --- | --- |
| [OASIS-1](https://www.oasis-brains.org/) | Motion correction, skull stripping, subcortical segmentation; resampled to 1 mm isotropic and zero-padded to \(256^3\) | 255 train / 159 test |
| [IXI](https://brain-development.org/ixi-dataset/) | FreeSurfer processing; resampled to 1 mm isotropic and zero-padded to \(256^3\) | 407 train / 174 test |

The provided JSON files currently use OASIS-1 path templates. Replace every `/path/to/your/data/...` entry with local NIfTI paths before training or testing. Medical volumes and pretrained checkpoints are not redistributed in this repository; train a model with `train.py` or place a released checkpoint at the path specified by `checkpoint` in the test config.

The example atlas test list currently contains pairs for one fixed atlas. To reproduce the paper protocol, create analogous pair lists for all three atlases and evaluate them separately.

Two registration tasks are supported:

1. **Template-based registration.** OASIS-1 scans are aligned to the MNI152 6th-generation template.
2. **Atlas-based registration.** Three test scans are used as fixed atlases, and the remaining test scans are registered to each atlas. Learning-based models are trained on randomly paired training scans.

### JSON formats

Training and validation lists contain one record per volume:

```json
[
  {
    "id": "OASIS_OAS1_0001_MR1",
    "image": "/path/to/your/data/OASIS_OAS1_0001_MR1.norm.nii.gz",
    "segment": "/path/to/your/data/OASIS_OAS1_0001_MR1.seg4.mni152.nii.gz"
  }
]
```

Test pairs contain the moving/fixed images and the corresponding label maps used for evaluation:

```json
[
  {
    "fixed_id": "MNI152",
    "moving_id": "OASIS_OAS1_0284_MR1",
    "set": "test",
    "fixed_image": "/path/to/your/data/MNI152_T1_1mm_brain_pad_RSP.nii.gz",
    "moving_image": "/path/to/your/data/OASIS_OAS1_0284_MR1.norm.nii.gz",
    "fixed_segment": "/path/to/your/data/MNI-maxprob-thr50-1mm_pad_RSP_oasis.nii.gz",
    "moving_segment": "/path/to/your/data/OASIS_OAS1_0284_MR1.seg4.mni152.nii.gz"
  }
]
```

For perturbed evaluation, point `moving_image` and `moving_segment` to the affinely transformed volumes.

### Perturbation protocol

Each method is evaluated under four initialization settings:

| Setting | Rotation | Scale | Shear | Translation |
| --- | --- | --- | --- | --- |
| Unperturbed | — | — | — | — |
| Small | \(\pm 15^\circ\) | \(1 \pm 0.05\) | \(\pm 2^\circ\) | \(\pm 0.05\) |
| Moderate | \(\pm 45^\circ\) | \(1 \pm 0.10\) | \(\pm 5^\circ\) | \(\pm 0.10\) |
| Large | \(\pm 90^\circ\) | \(1 \pm 0.20\) | \(\pm 10^\circ\) | \(\pm 0.20\) |

## Training

Update the data JSON paths and `solver.save_dir` in the training config, then run:

```bash
# Template-based registration on OASIS-1 → MNI152
python train.py --train_config experiments/template/train/train_config.json

# Atlas-based registration on OASIS-1
python train.py --train_config experiments/atlas/train/train_config.json
```

Default training settings follow the paper:

| Item | Value |
| --- | --- |
| Input size for affine estimation | \(128^3\) |
| Feature channels | 32, 64, 128, 256 |
| Keypoints per level | 32 |
| CBSA heads | 2 at \(16^3\) and \(32^3\) |
| Optimizer | AdamW, lr \(1 \times 10^{-4}\), weight decay \(1 \times 10^{-4}\) |
| Schedule | Cosine annealing |
| Epochs | 380 (30 warm-up epochs without affine augmentation) |
| Affine augmentation at full strength | rotation \(\pm 90^\circ\), scale \(1 \pm 0.2\), shear \(\pm 10^\circ\), translation \(\pm 0.2\) |
| Registration loss | MSE + NCC + Dice, each with weight 1 |
| GSCW | \(\lambda_{\mathrm{GSCW}} = 0.01\), applied at the finest level |
| Batch size | 1 |

Training logs are written under `save_dir`. Checkpoints are saved as `trikeymorph-XXXX.ckpt`, and the best validation model is stored as `trikeymorph-best.ckpt`. SwanLab is initialized in offline mode.

To resume training, set `solver.resume.checkpoint` to an existing checkpoint path.

## Inference

Set `checkpoint` in the test config to a trained weight file, then register the pairs listed in the test JSON:

```bash
python test.py \
  --data_pairs_json experiments/template/test/test_pairs.json \
  --test_config experiments/template/test/test_config.json \
  --out_dir outputs/template/unperturbed

python test.py \
  --data_pairs_json experiments/atlas/test/test_pairs.json \
  --test_config experiments/atlas/test/test_config.json \
  --out_dir outputs/atlas/unperturbed
```

Inference proceeds as follows:

1. Optionally pre-align the moving volume by matching intensity centers of mass.
2. Resize both volumes from \(256^3\) to \(128^3\) and estimate the affine matrix.
3. Apply the estimated transform to the original-resolution moving image and label map.
4. Save warped NIfTI files and a `warped.json` summary under `--out_dir`.

## Evaluation

```bash
python eval.py \
  --anatomy_json experiments/template/test/anatomy_4.json \
  --data_json outputs/template/unperturbed/warped.json \
  --result_json outputs/template/unperturbed/result.json \
  --result_xlsx outputs/template/unperturbed/result.xlsx \
  --num_pools 4

python eval.py \
  --anatomy_json experiments/atlas/test/anatomy_29.json \
  --data_json outputs/atlas/unperturbed/warped.json \
  --result_json outputs/atlas/unperturbed/result.json \
  --result_xlsx outputs/atlas/unperturbed/result.xlsx \
  --num_pools 4
```

By default, `eval.py` reports MSE, SSIM, NCC, NMI, DSC, HD, HD95, and ASSD. Use `--no_mse`, `--no_ssim`, `--no_ncc`, `--no_nmi`, `--no_dsc`, or `--no_dist` to disable individual metrics. The paper reports DSC and HD95:

- Template-based registration: caudate, cerebellum, putamen, and thalamus.
- Atlas-based registration: 29 anatomical labels listed in `experiments/atlas/test/anatomy_29.json`.

Keep `anatomy_*.json` consistent with the integer labels stored in the segmentation volumes.

## Results

On OASIS-1 template-based registration, the proposed method remains accurate under large perturbations, where the initial DSC is 0.024:

| Method | Unperturbed DSC / HD95 | Large DSC / HD95 |
| --- | --- | --- |
| ANTs | 0.686 / 6.04 | 0.400 / 37.34 |
| C2FViT | 0.695 / 5.38 | 0.434 / 17.94 |
| KeyMorph | 0.706 / 5.05 | 0.575 / 12.27 |
| KeyMorph-SR | 0.713 / 4.93 | 0.607 / 7.69 |
| Ours | **0.734 / 4.72** | **0.683 / 6.97** |

![Qualitative comparison on MNI152 template registration under large perturbation](assets/examples-mni152.png)

Additional quantitative tables, IXI results, and ablation studies are reported in the paper.

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhao2026multievidence,
  title   = {Multi-Evidence Keypoint Localization for Robust Affine Medical Image Registration},
  author  = {Zhao, Zhiqun and Li, Tu and Yang, Guangming and Song, Ling and Ma, Wei},
  journal = {Pattern Recognition},
  year    = {2026},
  note    = {To appear}
}
```

## Acknowledgements

This work was supported in part by the Beijing Natural Science Foundation under Grant Nos. 4254077 and 4252029, and funded by the Open Fund of Beijing Key Laboratory of Interdisciplinary Intelligent Technologies in Sports Medicine and Engineering. Computational experiments were performed using an NVIDIA A100 GPU provided by UnionStrong (Beijing) Technology Co., Ltd.

We thank the OASIS and IXI projects for providing the imaging data used in this study.

## License

A license file will be added with the public release. Until then, please contact the authors before redistributing the code.
