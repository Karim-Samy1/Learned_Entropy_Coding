# Learned Entropy Coding
---
## Run Milestone 1

From the project root, run:

```powershell
python -m run.run_m1
```
This creates the JPEG baseline, the extracted coefficient archive, and a CSV export under `outputs/m1_results`.

## Run Milestone 2

To train the model on DIV2K coefficients 
```powershell
python -m run.run_model_train_m2
```

To measure the bitrate reduction for baseline and learned context model
```powershell
python -m run.run_m2
```

