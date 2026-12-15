# Notebooks

Notebooks to run FaceFilter on Google Colab or Kaggle, which give you a free
GPU, or in a local Jupyter.

| Notebook | What it does | Needs | Open |
|---|---|---|---|
| [`01_train_landmarks.ipynb`](01_train_landmarks.ipynb) | Train the landmark ResNet on 300-W, plot its metrics, save the model | GPU, dataset (1.8 GB) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kazutaka7158/FaceFilter/blob/main/notebooks/01_train_landmarks.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/kazutaka7158/FaceFilter/blob/main/notebooks/01_train_landmarks.ipynb) |
| [`02_evaluate_landmarks.ipynb`](02_evaluate_landmarks.ipynb) | Metrics of a checkpoint on the test set: CED curve, error per source dataset, worst faces | dataset, checkpoint | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kazutaka7158/FaceFilter/blob/main/notebooks/02_evaluate_landmarks.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/kazutaka7158/FaceFilter/blob/main/notebooks/02_evaluate_landmarks.ipynb) |
| [`03_face_filter.ipynb`](03_face_filter.ipynb) | Apply the filters to a photo (upload or webcam photo on Colab) and to a video | weights (~500 MB) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kazutaka7158/FaceFilter/blob/main/notebooks/03_face_filter.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/kazutaka7158/FaceFilter/blob/main/notebooks/03_face_filter.ipynb) |

The badges open the notebooks from the `main` branch.

## How they work

The first cell of every notebook:

1. clones this repository (the branch in `BRANCH`) to `/content/FaceFilter`
   on Colab or `/tmp/FaceFilter` on Kaggle;
2. installs what the platform lacks (Hydra 1.4, albumentations,
   ultralytics, rich, gdown) and keeps its own PyTorch, which matches its
   GPU;
3. makes `src/` importable without installing the package, so the
   project's `requires-python >= 3.14` does not get in the way on Colab and
   Kaggle, which run older Python versions;
4. points `logs/` to a folder that is kept after the session.

Weights and the dataset are downloaded from the Google Drive links in the
main [README](../README.md) with `gdown`, unless they are already there.

## Platform notes

**Colab**
- Pick a GPU: *Runtime → Change runtime type → T4 GPU*.
- Tick `SAVE_TO_DRIVE` in the first cell to keep logs in
  `MyDrive/FaceFilter/logs`. Otherwise they are lost when the runtime
  stops; `01_train_landmarks.ipynb` also offers the run as a zip download.
- TensorBoard is shown inline.

**Kaggle**
- *Settings → Accelerator → GPU T4 x2* and *Settings → Internet → On*
  (needed to clone the repository and download files).
- Logs are written to `/kaggle/working/logs`, which Kaggle keeps as the
  notebook's output. The repository and the dataset stay in `/tmp`, so they
  are not saved as output.
- If Google Drive refuses a download, add the file or the dataset with
  *Add Input*. A dataset folder that holds `labels_ibug_300W_train.xml`, or
  a file named `yolov8m_200e.pt` or `resnet_landmark.pth`, is found
  automatically under `/kaggle/input`.

**Local Jupyter**
- Open the notebooks from a clone after `uv sync`, with the project's
  environment as the kernel. Nothing is installed or cloned. Logs stay in
  `logs/` and other results go to `outputs/`.

## Limits

- Google Drive allows a limited number of downloads of a shared file per
  day. When the limit is hit, `gdown` fails; try again later or upload the
  file yourself.
- A notebook cannot open a live webcam window, so `03_face_filter.ipynb`
  takes a single webcam photo (Colab only) instead of the real-time mode of
  `facefilter`.
- [`nb_utils.py`](nb_utils.py) holds the helpers the notebooks share. It is
  not part of the `facefilter` package.
