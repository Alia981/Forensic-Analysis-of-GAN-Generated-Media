# Forensic Analysis of GAN-Generated Media: Cross-Dataset Deepfake Detection Using EfficientNet and Bidirectional LSTMs

A final-year B.Tech (Information Technology) project. It detects deepfake videos by combining **spatial** evidence from each face frame (EfficientNet-B0) with **temporal** evidence across frames (Bidirectional LSTM), and it is evaluated on datasets the model never saw during training. A web app (**DeepGuard**) lets anyone upload a video and get a REAL / FAKE verdict with Grad-CAM heatmaps.

> **Status:** research prototype. Trained weights are not included, and the results table below must be filled in from your own runs.

## Why this project

Most deepfake detectors score well on the dataset they were trained on and fail on manipulation methods they have not seen. This project treats detection as a **generalisation problem**: train on one dataset (FaceForensics++), test on others (Celeb-DF v2, DFDC), and report the performance drop honestly.

## Features

- Face extraction from video (MTCNN, with an OpenCV fallback)
- EfficientNet-B0 + BiLSTM clip classifier (PyTorch)
- Two ablations for comparison: unidirectional LSTM and frame-level CNN only
- Video-level train/validation/test split (no video appears in two splits)
- In-dataset and cross-dataset evaluation: accuracy, precision, recall, F1, AUC and AUC drop, plus ROC curves
- Grad-CAM heatmaps that show which facial regions influenced the decision
- Web app with Upload, Analyze and Cancel buttons (FastAPI + a single HTML page)
- Google Colab notebook for training on a free GPU

## How it works

```mermaid
flowchart LR
    A[Video] --> B[Sample 10-20 frames]
    B --> C[MTCNN face crop 224x224]
    C --> D[EfficientNet-B0<br/>1280-d feature per frame]
    D --> E[Bidirectional LSTM<br/>over the frame sequence]
    E --> F[Mean pool + linear layer]
    F --> G[P fake]
    D -. gradients .-> H[Grad-CAM heatmaps]
```

| Part | Details |
|---|---|
| Spatial model | EfficientNet-B0, ImageNet-pretrained, 1280-d feature per frame |
| Temporal model | Bidirectional LSTM, hidden size 256, mean over time, then one linear layer |
| Loss / optimiser | Binary cross-entropy with class weight, AdamW (backbone learning rate = lr / 10), cosine schedule |
| Training schedule | CNN frozen for the first 2 epochs, mixed precision on GPU, early stopping on validation AUC |
| Augmentation | Horizontal flip, brightness change, random JPEG compression (same for all frames of a clip) |
| Split | 70 / 15 / 15 by video, seeded (`--seed 42`) |

## Repository structure

```
model.py          network (EfficientNet-B0 + BiLSTM, with lstm / cnn-only ablations)
dataset.py        frame dataset, video-level split, augmentation
faces.py          frame reading and face detection / cropping
preprocess.py     command-line face extraction from a folder of videos
train.py          training with validation and early stopping
evaluate.py       in-dataset + cross-dataset metrics, results.json, roc.png
gradcam.py        Grad-CAM heatmaps
predict.py        classify one video from the command line
app.py            web app (FastAPI + one HTML page)
smoke_test.py     end-to-end self-test on synthetic data
requirements.txt
```

## Installation

Python 3.10 or newer. A GPU is strongly recommended for training (a free Colab T4 is enough).

```bash
pip install -r requirements.txt
# If facenet-pytorch changes your PyTorch version (common on Colab):
#   pip install facenet-pytorch --no-deps
python smoke_test.py      # about 1 minute, must end with: SMOKE TEST PASSED
```

The smoke test uses synthetic images. It checks that the code runs, not that the model detects real deepfakes.

## Datasets

You must obtain access yourself and follow each dataset's terms of use (research use).

| Dataset | Use | Source |
|---|---|---|
| FaceForensics++ (c23) | training, validation, in-dataset test | https://github.com/ondyari/FaceForensics |
| Celeb-DF v2 | unseen test set | https://github.com/yuezunli/celeb-deepfakeforensics |
| DFDC (optional) | unseen test set | Kaggle, "Deepfake Detection Challenge" |

After face extraction the data must look like this:

```
data/<dataset_name>/real/<video_id>/00.jpg ... 19.jpg
data/<dataset_name>/fake/<video_id>/00.jpg ... 19.jpg
```

with dataset names `ffpp`, `celebdf` and `dfdc`. If a copy of a dataset ships frames (PNG images) instead of videos, crop the faces from those frames into the same layout.

## Usage

**1. Extract faces** (one call per folder of videos)

```bash
python preprocess.py --videos <folder_with_real_videos> --label real --out data/ffpp --prefix real
python preprocess.py --videos <folder_with_fake_videos> --label fake --out data/ffpp --prefix fake
```

**2. Train** the proposed model and the two comparison models with the same settings

```bash
python train.py --data data --train-set ffpp --temporal bilstm --epochs 8 --frames 10 --out runs/bilstm
python train.py --data data --train-set ffpp --temporal lstm   --epochs 8 --frames 10 --out runs/lstm
python train.py --data data --train-set ffpp --temporal none   --epochs 8 --frames 10 --out runs/cnn_only
```

**3. Evaluate** on the held-out test split and on the unseen datasets

```bash
python evaluate.py --ckpt runs/bilstm/best.pt --data data --cross-sets celebdf dfdc
```

This writes `results.json` and `roc.png` next to the checkpoint. A dataset that is not found is skipped.

**4. Classify a single video**

```bash
python predict.py my_video.mp4 --ckpt runs/bilstm/best.pt --out result/
```

**5. Run the web app**

```bash
CKPT=runs/bilstm/best.pt APP_NAME=DeepGuard uvicorn app:app --port 8000
# Windows PowerShell:  $env:CKPT="runs/bilstm/best.pt"; uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000, then:

1. **Upload video**: choose a file or drag it onto the box (MP4, AVI, MOV, WEBM, up to 100 MB).
2. **Analyze**: shows REAL or FAKE, the fake probability, the confidence and Grad-CAM heatmaps.
3. **Cancel**: stops a running analysis, or clears the chosen video.

Use a clip of 3 to 10 seconds where one face is large, well lit and looks towards the camera.

To share the app from Google Colab, use `pyngrok` with a free ngrok authtoken (see the notebook).

## Results

Fill this in from `runs/*/results.json` after training. Do not copy numbers from other papers.

| Model | Test set | Accuracy | F1 | AUC | AUC drop |
|---|---|---|---|---|---|
| EfficientNet-B0 + BiLSTM (proposed) | FaceForensics++ (test split) | 0.6429 | 0.6667 | 0.5714 | -0.0670 |
| | Celeb-DF v2 | 0.6300 | 0.7040 | 0.6384 | |
| EfficientNet-B0 + LSTM | FaceForensics++ (test split) | 0.6429 | 0.6154 | 0.6531 | 0.0307 |
| | Celeb-DF v2 | 0.5800 | 0.6769 | 0.6224 | |
| EfficientNet-B0 only | FaceForensics++ (test split) | 0.7857 | 0.8000 | 0.6531 | 0.0863 |
| | Celeb-DF v2 | 0.5300 | 0.6519 | 0.5668 | |

*AUC drop = AUC on FaceForensics++ test split minus AUC on the unseen dataset.*

## Limitations

- Trained on a small subset, so results vary a lot between runs. Use as many videos as your time allows and report the spread.
- Only analyses faces. It does not detect fully synthetic scenes, voice cloning or audio.
- Detection accuracy drops on heavy compression, very low resolution, unusual poses, occlusion (masks, sunglasses) and manipulation methods not seen in training.
- Cross-dataset performance is expected to be lower than in-dataset performance. That gap is what this project measures.
- A REAL or FAKE verdict is a statistical estimate, not forensic proof.

## Responsible use

This tool is meant for education and research. Do not use its output as the only basis for accusing anyone or for legal, employment or moderation decisions. Do not upload videos of people without their permission.

## References

1. A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, "FaceForensics++: Learning to detect manipulated facial images," in *Proc. IEEE/CVF ICCV*, 2019, pp. 1-11.
2. Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, "Celeb-DF: A large-scale challenging dataset for DeepFake forensics," in *Proc. IEEE/CVF CVPR*, 2020, pp. 3207-3216.
3. B. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) dataset," arXiv:2006.07397, 2020.
4. M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105-6114.
5. D. Güera and E. J. Delp, "Deepfake video detection using recurrent neural networks," in *Proc. IEEE AVSS*, 2018, pp. 1-6.
6. E. Sabir et al., "Recurrent convolutional strategies for face manipulation detection in videos," in *Proc. IEEE/CVF CVPR Workshops*, 2019, pp. 80-87.
7. K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, "Joint face detection and alignment using multitask cascaded convolutional networks," *IEEE Signal Process. Lett.*, vol. 23, no. 10, pp. 1499-1503, 2016.
8. M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks," *IEEE Trans. Signal Process.*, vol. 45, no. 11, pp. 2673-2681, 1997.
9. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618-626.
10. L. Li et al., "Face X-Ray for more general face forgery detection," in *Proc. IEEE/CVF CVPR*, 2020, pp. 5001-5010.
11. A. Haliassos et al., "Lips don't lie: A generalisable and robust approach to face forgery detection," in *Proc. IEEE/CVF CVPR*, 2021, pp. 5039-5049.
12. D. Afchar, V. Nozick, J. Yamagishi, and I. Echizen, "MesoNet: A compact facial video forgery detection network," in *Proc. IEEE WIFS*, 2018, pp. 1-7.
13. L. Verdoliva, "Media forensics and DeepFakes: An overview," *IEEE J. Sel. Topics Signal Process.*, vol. 14, no. 5, pp. 910-932, 2020.
14. T. Karras, S. Laine, and T. Aila, "A style-based generator architecture for generative adversarial networks," in *Proc. IEEE/CVF CVPR*, 2019, pp. 4401-4410.

## Team

B.Tech Information Technology, IV Year, Section B, Group 9, Vignan's Institute of Information Technology (Autonomous), Visakhapatnam.

- P. Nanditha Valli Varalaxmi
- J. Anuj Kumar
- K. Divya
- P. Hanisha
- G. Bargav

**Project guide:** Ms. K. Lakshmi Prasanna

## License

Add the license of your choice (for example MIT) as a `LICENSE` file. Dataset licenses are separate and set by their owners.
