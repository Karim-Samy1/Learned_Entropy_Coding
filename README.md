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
## Run Milestone 3
M3 uses the existing M2 model and arithmetic coder;
The default model is trained at JPEG quality 75. 

```powershell
python -m run.run_m3
```

To reproduce the context-model vs context-free model results :

```powershell
python -m m3_utils.context_model_comparison
```