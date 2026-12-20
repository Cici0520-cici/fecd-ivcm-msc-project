# Stage 2: Corneal Layer Classifier and Endothelium Filter

This stage trains a four-class corneal layer classifier and uses it to select Endothelium images for downstream FECD/guttae analysis.

## Classes

- Epithelium
- Nerve
- Stroma
- Endothelium

## Main Scripts

- `01_prepare_layer_data.py`: prepare image-level layer classification manifests.
- `06_prepare_layer_data_patient_split.py`: prepare patient-level train/validation/test manifests.
- `02_train_layer_classifier.py`: train a ResNet18 or ViT-B/16 four-class classifier.
- `03_run_endothelium_inference.py`: run inference on Stage 1 clean corneal images.
- `07_analyze_patient_level_split_distribution.py`: verify patient distribution and no patient overlap.
- `08_run_external_folder_inference.py`: validate on an external folder with known expected label, e.g. CornPro Nerve.
- `10_run_external_labeled_layer_validation.py`: validate on an externally labelled corneal layer dataset.
- `11_summarize_external_validation_cohort.py`: summarise external validation by device/disease/patient.
- `12_prepare_folder_qc_package.py`: create folder-based QC packages for clinical review.
- `13_count_folder_qc_results.py`: count returned folder QC labels.
- `16_analyze_folder_qc_with_thresholds.py`: merge QC labels with model probabilities and scan thresholds.
- `17_create_final_endothelium_pool.py`: create the final p_endothelium >= 0.997 Endothelium pool.
- `19_pretrain_mae.py`: MAE pretraining on the existing patient-level training split, from random or official ImageNet MAE encoder weights.
- `21_evaluate_external_vit.py`: evaluate a native ViT classifier on external HRT2/HRT3 images.

## ImageNet MAE followed by IVCM MAE

This experiment starts with the official `mae_pretrain_vit_base.pth` encoder,
continues masked-image reconstruction on IVCM training images, then transfers the
encoder to the four-class classifier. The downloaded checkpoint has no decoder;
the existing ConLayer decoder starts randomly. This uses our existing MAE
adaptation and is not an exact reproduction of RETFound's implementation.

Only `train_layers.csv` image paths enter the MAE dataset; layer labels are
ignored. Validation/test metadata are used to check patient separation, and their
images are reserved for downstream evaluation. Keep the existing patient-level
manifests and NAS image root when comparing with previous runs. Image decoding,
augmentation, normalization, masking and the reconstruction objective are shared
with the random-initialized IVCM-MAE experiment.

From the repository root on Jackpot, first check the actual official checkpoint
transfer, decoder preservation, masked forward/backward pass, parameter update,
and native encoder-to-classifier export:

```bash
CONLAYER_IMAGENET_MAE_CHECKPOINT=/home/schen/yxl_work/pretrained/mae/mae_pretrain_vit_base.pth \
  /usr/bin/python3 -B -m unittest discover -s Stage2_CornealLayerClassifier/tests -v
```

Without that environment variable, only the metadata tests run; the real tensor
test is explicitly skipped. This check uses synthetic inputs and does not test
the readability of NAS/RDSS images. For an image pipeline check, use a distinct
smoke run before starting the formal budget:

```bash
/usr/bin/python3 -B -u Stage2_CornealLayerClassifier/scripts/19_pretrain_mae.py \
  --config Stage2_CornealLayerClassifier/config.example.json --profile linux \
  --manifest-dir /home/schen/FECD_Project/Stage2_EndotheliumFilter/data/manifests_patient_level \
  --run-name mae_imagenet_ivcm_probe_01 --initialization imagenet_mae \
  --imagenet-mae-checkpoint /home/schen/yxl_work/pretrained/mae/mae_pretrain_vit_base.pth \
  --smoke-test --device cuda:0
```

For a formal run, use a new run name such as `mae_imagenet_ivcm800_s42_01`, replace
`--smoke-test` with `--epochs 800 --batch-size 32 --num-workers 0`, and retain
the configured 40-epoch warmup and milestones. The script pauses after epochs
100, 200, 400 and 600. Continue each stage with the original formal command plus
`--resume`; epoch 800 is retained in the final checkpoint pair. The full
800-epoch learning-rate schedule is used from the beginning.

The encoder transfer occurs after model construction, so constructor
initialization cannot overwrite the loaded weights or position embeddings.
Position embeddings remain frozen during MAE pretraining. Checkpoints/configs
retain the source path, SHA256, transfer report and decoder initialization.
Resume restores this run's model, optimizer, scaler and RNG state; it does not
reopen or reapply the original ImageNet file. Keep the same initialization
arguments and code version on resume. Older runs created before this change
should be resumed with their original source version because source hashes and
training specifications are checked strictly.

Outputs are under `<output_dir>/pretraining/<run-name>/`:

- `reports/run_config.json`: experiment settings, initialization source and code provenance.
- `reports/train.log` and `reports/training_history.json`: progress and reconstruction loss.
- `checkpoints/encoder.pth`: encoder for downstream classification.
- `checkpoints/latest_checkpoint.pth`: paired full training state for resume and provenance checks.
- `milestones/epoch_0100/checkpoints/` (and other milestones): immutable checkpoint pairs.

Fine-tune each candidate using `02_train_layer_classifier.py --initialization mae
--mae-checkpoint <candidate>/checkpoints/encoder.pth --architecture vit_b_16`,
with the same manifests, image root and 100-epoch classification setup as the
previous experiment. Use distinct run names. Classifier reports preserve the
ImageNet source through `run.initialization_source.pretraining_initialization`.
Choose candidates using validation performance before evaluating the selected
model on internal test and external datasets.

## Main Results

Selected result files are stored under:

- `selected_outputs/stage2_layer_classifier/`
- `selected_outputs/stage2_qc_final_pool/`
- `selected_outputs/external_validation/`
