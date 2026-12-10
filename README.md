# Linear Regression vs. Deep Learning Models for Forecasting Glaucoma Vision Loss (CS 184A, Group 8)

project.ipynb — Notebook  
project.html — project.ipynb with cell outputs.  
requirements.txt — Python packages needed to run the notebook.  
data/uwhvf_sample_fold0.csv — UWHVF sample: all tests of the 482 eyes of the held-out patients of cross-validation fold 0 (cleaned, 52 points).  
data/indiana_24-2_clean.csv — Cleaned Indiana University HFA 24-2 tests (329 eyes), the external test set.  
models/final/gru.pt — GRU trained on all UWHVF (used for Indiana).  
models/final/gru_fold0.pt — GRU trained without CV fold 0 (used for the UWHVF sample).  
models/final/lstm.pt — LSTM trained on all UWHVF.  
models/final/lstm_fold0.pt — LSTM trained without CV fold 0.  
models/final/cnn.pt — CNN trained on all UWHVF.  
models/final/cnn_fold0.pt — CNN trained without CV fold 0.  
results/final/setting_GRU.json — GRU settings chosen on validation (hidden size, output type).  
results/final/setting_LSTM.json — LSTM settings chosen on validation.  
results/final/setting_CNN.json — CNN settings chosen on validation (kernel size, pooling, target standardisation).  
results/final/tuning.csv — Validation MAE of every setting tried for the GRU, LSTM and CNN.  
results/final/training_log_{GRU,LSTM,CNN}.json — Epochs run and best epoch per fold and for the final model (Table A1).  
results/final/eyes.csv — Tests per eye and follow-up years for every eye of both datasets (Figure 3).  
results/final/dataset_summary.csv — Table 1: patients, eyes, tests, follow-up of UWHVF and Indiana.  
results/final/summary.csv — Main result: MAE and RMSE with 95% patient-bootstrap CIs, UWHVF 5-fold CV and Indiana.  
results/final/vs_gru.csv — Paired MAE differences of every model vs. the GRU, with 95% CIs.  
results/final/by_k.csv — MAE by number of past tests.  
results/final/by_span.csv — MAE by years covered by the past tests.  
results/final/by_progression.csv — MAE for worsening vs. stable eyes.  
results/final/by_severity.csv — MAE by damage level (MD of the last input test).  
results/final/by_region.csv — MAE at at-risk vs. healthy-far points.  
results/final/by_region_and_k.csv — MAE at at-risk vs. healthy-far points by number of past tests.  
results/final/region_noise.csv — Noise floor at each point group (retests ≤ 90 days apart).  
results/final/noise.csv — Overall noise floor (retests ≤ 90 days apart).  
results/final/indiana_by_diagnosis.csv — Indiana MAE for glaucoma, suspect and normal eyes.  
results/final/sensitivity.csv — GRU trained with MSE vs. MAE loss; CNN with 1 vs. 3 input tests.  
src/data.py — Loads and cleans UWHVF and Indiana (52 points, right-eye orientation, clip to 0–40 dB, merge same-day tests).  
src/pairs.py — Builds forecasting examples (first k tests → test k+1), patient-split CV folds and validation splits.  
src/evaluate.py — MAE/RMSE, patient bootstrap CIs, breakdowns, noise floor, at-risk/healthy point masks.  
src/lr_models.py — No-change, LR and NN smoothed LR forecasts (sklearn LinearRegression).  
src/rnn_models.py — GRU and LSTM forecasters and their dataset class (PyTorch).  
src/cnn_model.py — CNN forecaster on the 8×9 visual-field grid and its dataset class (PyTorch).  
src/train_final.py — Trains every model: validation grid, training loop with early stopping, 5-fold CV and Indiana forecasts (~1.5 h CPU).  
src/analysis_final.py — Computes every results/final table from the saved forecasts (the notebook draws the figures from these tables).  

Data sources: UWHVF (https://github.com/uw-biomedical-ml/uwhvf, BSD-3) and Indiana University Retinal NFL and Perimetry data (https://nflperim.iu.edu).
