# Human Activity Recognition (UCI HAR) — RNN / GRU / LSTM (TensorFlow/Keras)

This repository contains a clean, reproducible implementation of **Human Activity Recognition (HAR)** on the classic **UCI HAR** dataset using a family of recurrent neural networks: **SimpleRNN**, **GRU**, and **LSTM**.  
The project compares 3 progressively improved variants for each architecture and reports test-set results.

> Notebook: `HAR_Final (1).ipynb`

## Overview
- **Goal:** classify smartphone motion sequences into 6 activities: `WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING`.
- **Data:** tri-axial accelerometer & gyroscope time series (9 channels) from the UCI HAR dataset.
- **Windowing:** fixed-length windows of **128** timesteps with **9** input features per step.
- **Shapes:** `X_train (7352, 128, 9)`, `y_train (7352,)`.

The notebook **downloads & extracts** the dataset automatically and builds efficient `tf.data` pipelines with caching, shuffling, batching, and prefetching.

## Methods
### Data pipeline
- Load raw signal files from `https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI HAR Dataset.zip`.
- One-hot encode labels for 6 classes.
- Build `tf.data.Dataset` for train/test:
  - `cache()` → `shuffle(5000)` → `batch(128)` → `prefetch(AUTOTUNE)` (train)
  - `batch(128)` → `prefetch(AUTOTUNE)` (test)

### Model families
Each family has **three variants** (1→2→3) that add stabilization and regularization:
- **Baselines:** stacked recurrent layers (128→64 or 128→64→32) + `Dropout(0.2)` + `Dense(n_classes)`.
- **+ LayerNorm:** add `LayerNormalization()` after recurrent blocks.
- **+ Robustness:** add `GaussianNoise(0.1)`, `recurrent_dropout=0.2`, and **gradient clipping** (`clipnorm=1.0`).



### Training setup
- **Optimizer:** Adam (`learning_rate = 2.5e-3`).
- **Loss:** `CategoricalCrossentropy(from_logits=True)`.
- **Regularization:** L2 (`lambda = 1.5e-3`) + Dropout (0.2).
- **Callbacks:** EarlyStopping (`patience=3`, restore best), **Cosine LR schedule** and/or **ReduceLROnPlateau** as noted per model.
- **Epochs/Batch:** 50 epochs, batch size 128.
- **Mixed/Accelerated:** `jit_compile=True` enabled on Keras models.

## Results (test set)
Best overall model: **`gru_model_3`** — **Test Accuracy ≈ 0.9410**.

| Model | Arch | Noise | Norm | Recur Drop | Clip | Callbacks | Test Acc | Test Loss |
|---|---|---|---|---|---|---|---:|---:|
| `gru_model_3` | GRU | GaussianNoise | LayerNorm | Yes | Yes | Cosine LR | 0.9410 | 0.2901 |
| `gru_model_2` | GRU | — | LayerNorm | — | — | Cosine LR | 0.9189 | 0.3214 |
| `lstm_model_3` | LSTM | GaussianNoise | LayerNorm | Yes | Yes | Cosine LR | 0.9125 | 0.3618 |
| `gru_model_1` | GRU | — | — | — | — | ReduceLROnPlateau | 0.9063 | 0.2761 |
| `lstm_model_2` | LSTM | — | LayerNorm | — | — | Cosine LR | 0.9050 | 0.3395 |
| `lstm_model_1` | LSTM | — | — | — | — | ReduceLROnPlateau | 0.6047 | 0.9359 |
| `rnn_model_2` | RNN | — | LayerNorm | — | — | Cosine LR | 0.5640 | 1.2430 |
| `rnn_model_1` | RNN | — | — | — | — | ReduceLROnPlateau | 0.5158 | 1.3543 |
| `rnn_model_3` | RNN | GaussianNoise | LayerNorm | Yes | Yes | Cosine LR | 0.4089 | 1.3544 |




## Dataset
- UCI Machine Learning Repository — Human Activity Recognition Using Smartphones Dataset (UCI HAR)

## References
1. Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. IEEE.5
2. Kulsoom, Farzana, et al. "A review of machine learning-based human activity recognition for diverse applications." Neural Computing and Applications 34.21 (2022): 18289-18324.
3. Nazari, Farhad, et al. "Comparison of deep learning techniques on human activity recognition using ankle inertial signals." 2022 IEEE International Conference on Systems, Man, and Cybernetics (SMC). IEEE, 2022.
4. Khan, Murad, and Yousef Hossni. "A comparative analysis of LSTM models aided with attention and squeeze and excitation blocks for activity recognition." Scientific Reports 15.1 (2025): 3858.
5. Mekruksavanich, Sakorn, and Anuchit Jitpattanakul. "Lstm networks using smartphone data for sensor-based human activity recognition in smart homes." Sensors 21.5 (2021): 1636.
6. Hossain, Md Meem, et al. "Benchmarking Classical, Deep, and Generative Models for Human Activity Recognition." arXiv preprint arXiv:2501.08471 (2025).
7. Zhou, Haotian, et al. "Efficient human activity recognition on edge devices using DeepConv LSTM architectures." Scientific Reports 15.1 (2025): 13830.
8. Chen, Kaixuan, et al. "Deep learning for sensor-based human activity recognition: Overview, challenges, and opportunities." ACM Computing Surveys (CSUR) 54.4 (2021): 1-40.
9. Gu, Fuqiang, et al. "A survey on deep learning for human activity recognition." ACM Computing Surveys (CSUR) 54.8 (2021): 1-34.
10. Vrigkas, Michalis, Christophoros Nikou, and Ioannis A. Kakadiaris. "A review of human activity recognition methods." Frontiers in Robotics and AI 2 (2015): 28.
11. Ramasamy Ramamurthy, Sreenivasan, and Nirmalya Roy. "Recent trends in machine learning for human activity recognition A survey." Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery 8.4 (2018): e1254.
12. Khatun, Mst Alema, et al. "Deep CNN-LSTM with self-attention model for human activity recognition using wearable sensor." IEEE Journal of Translational Engineering in Health and Medicine 10 (2022): 1-16.
13. Hossain, Md Meem, et al. "Benchmarking Classical, Deep, and Generative Models for Human Activity Recognition." arXiv preprint arXiv:2501.08471 (2025).
14. Anguita, D., et al. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN.
15. Ordóñez, F. J., & Roggen, D. (2016). Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. Sensors.
16. Hammerla, N. Y., et al. (2016). Deep, Convolutional, and Recurrent Models for Human Activity Recognition Using Wearables. IJCAI.
17. Jiang, W., & Yin, Z. (2015). Human Activity Recognition Using Wearable Sensors by Deep Convolutional Neural Networks. ACM ICMI.
18. Ha, S., et al. (2015). Multi-modal Convolutional Neural Networks for Activity Recognition. IEEE Sensors Applications Symposium.

## Acknowledgements
- UCI HAR dataset creators
- Keras/TensorFlow team & community