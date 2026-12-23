# Crop classification from satellite and ground images

Classical machine learning and deep learning, compared on the same test splits, on a CPU.

## Results (test sets)

| Task | Model | Accuracy | Macro F1 | Accuracy, 25% of image hidden |
|---|---|---|---|---|
| Ground photos, 30 crops (119 test) | SVM on colour/texture/edge features | 29.4% | 0.291 | 20.2% |
| Ground photos, 30 crops (119 test) | ResNet-18, last block fine-tuned | 88.2% | 0.883 | 73.9% |
| Satellite, 10 land-use classes (5,400 test) | SVM on colour/texture/edge features | 91.9% | 0.915 | 38.9% |
| Satellite, 10 land-use classes (5,400 test) | ResNet-18, fully fine-tuned | 98.2% | 0.982 | 96.6% |

Satellite, cultivated vs not (AnnualCrop and PermanentCrop count as cultivated): 99.3%.

### Occlusion finding

The first satellite ResNet scored 98.0% on clean tiles but only **35.5%** with a quarter of each tile
covered. Adding random patch erasing to training raised this to 96.6% with no loss on clean tiles.
The first run is kept in `reports/satellite_dl_no_erasing.json`.
This change was made after seeing that test result, so treat 96.6% as slightly optimistic.

### Human review queue

Predictions below a confidence threshold (chosen on validation data) are flagged for a person.

| Task | Accepted automatically | Accuracy of accepted |
|---|---|---|
| Satellite | 98.0% | 99.1% |
| Ground | 92.4% | 90.9% |

## Run it

```powershell
cd crop-classification
.venv\Scripts\activate
python download.py                       # data and pretrained weights
python train_ml.py ground                # or: satellite
python train_dl.py ground                # about 3 min; satellite about 15 min
python predict.py ground path\to\images --csv labels.csv
streamlit run app.py
```

To set up on another machine: create a venv, then follow `requirements.txt`.
PyTorch 2.5.1 is pinned because it is the version this project was built and tested with.

## Method

- **Satellite data:** [EuroSAT RGB](https://huggingface.co/datasets/blanchon/EuroSAT_RGB), published train/val/test splits.
- **Ground data:** [Agricultural crop images](https://www.kaggle.com/datasets/mdwaquarazam/agricultural-crops-image-classification),
  829 photos. Split about 70/15/15 by class, keeping look-alike photos (perceptual hash) in the same split.
- Model choice, temperature and review threshold use validation data only.
- Occlusion test: one grey square covering 25% of the image, at a random position (fixed seed).
- One training run per model, so small differences are within run-to-run noise.

## Limits

- EuroSAT is European Sentinel-2 imagery and labels **land use, not crop species**.
  It does not show that the model works on Indian fields.
- The ground photos are web images, many of them close-ups, **not street-view** captures.
- With 3 to 6 test photos per crop, per-crop scores are very rough.
- The model always picks one of its classes, including for images of something else.
- Check each dataset's licence before any use beyond study.

## Next steps

Geotagged Indian street-view images and multi-date Sentinel-2 tiles labelled by crop, then
retrain and test on districts held out from training.
