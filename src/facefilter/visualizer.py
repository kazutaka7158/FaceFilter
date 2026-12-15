import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

# albumentations.Normalize defaults (ImageNet statistics)
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


class Visualizer():
    """Plot 300-W samples, augmentations and model predictions.

    Every ``visual_*`` method takes a row index; pass ``None`` (or use the
    ``visual_random_*`` variants) to pick a random row.
    """

    def __init__(self,
                 dataset: pd.DataFrame,
                 data_path: str,
                 input_size: int,
                 model: torch.nn.Module = None,
                 transform=None,
                 num_points: int = 68):
        self.dataset = dataset.reset_index(drop=True)
        self.data_path = data_path
        self.model = model
        self.input_size = input_size
        self.num_points = num_points
        self.transform = transform or A.Compose([
            A.RGBShift(r_shift_limit=15,
                       g_shift_limit=15,
                       b_shift_limit=15),
            A.RandomBrightnessContrast(),
            A.Blur(),
            A.Resize(self.input_size, self.input_size),
            A.Normalize(),
            ToTensorV2()
        ], keypoint_params=A.KeypointParams(format='xy',
                                            remove_invisible=False))
        self._model_transform = A.Compose([
            A.Resize(self.input_size, self.input_size),
            A.Normalize(),
            ToTensorV2()
        ])

    # ----- public API -------------------------------------------------
    def visual_raw_data(self, idx=None):
        idx = self._pick(idx)
        self._show(self._load_image(idx), self._label_points(idx))

    def visual_random_raw_data(self):
        self.visual_raw_data()

    def visual_preprocessed_data(self, idx=None):
        """The model's input crop, with labels mapped into crop pixels."""
        idx = self._pick(idx)
        image = self._process_image_(idx).squeeze(0)
        self._show(image, self._label_points_in_crop(idx))

    def visual_random_preprocessed_data(self):
        self.visual_preprocessed_data()

    def visual_predicted_image(self, idx=None):
        """Label vs prediction on the resized face crop."""
        idx = self._pick(idx)
        pred = self._get_pred_(self._process_image_(idx))
        left, top, width, height = self._box(idx)
        crop = self._load_image(idx).crop((left, top, left + width,
                                           top + height))
        crop = crop.resize((self.input_size, self.input_size))
        self._show_pair(crop, self._label_points_in_crop(idx),
                        (pred + 0.5) * self.input_size)

    def visual_random_predicted_image(self, num_of_pics: int = 1):
        """Label vs prediction on the full image, for random rows."""
        for _ in range(num_of_pics):
            idx = self._pick(None)
            pred = self._get_pred_(self._process_image_(idx))
            left, top, width, height = self._box(idx)
            pred_points = (pred + 0.5) * [width, height] + [left, top]
            self._show_pair(self._load_image(idx), self._label_points(idx),
                            pred_points)

    def visual_augmented_image(self, idx=None):
        idx = self._pick(idx)
        image = np.array(self._load_image(idx))
        keypoints = [tuple(p) for p in self._label_points(idx)]
        augmentation = self.transform(image=image, keypoints=keypoints)
        self._show(augmentation["image"],
                   np.asarray(augmentation["keypoints"]))

    def visual_random_augmented_image(self):
        self.visual_augmented_image()

    # ----- helpers ----------------------------------------------------
    def _pick(self, idx):
        if idx is None:
            idx = torch.randint(0, len(self.dataset), (1,)).item()
        return idx

    def _box(self, idx):
        row = self.dataset.loc[idx]
        return (row["box_left"], row["box_top"], row["box_width"],
                row["box_height"])

    def _load_image(self, idx) -> Image.Image:
        path = f"{self.data_path}/{self.dataset['image'].loc[idx]}"
        with Image.open(path) as img:
            return img.convert("RGB")

    def _label_points(self, idx) -> np.ndarray:
        row = self.dataset.loc[idx]
        return np.stack([row["pointX"], row["pointY"]], axis=1)

    def _label_points_in_crop(self, idx) -> np.ndarray:
        left, top, width, height = self._box(idx)
        scale = np.array([width, height]) / self.input_size
        return (self._label_points(idx) - [left, top]) / scale

    def _process_image_(self, idx) -> torch.Tensor:
        """Crop to the face box and normalize: model input of (1, 3, S, S)."""
        left, top, width, height = self._box(idx)
        crop = self._load_image(idx).crop((left, top, left + width,
                                           top + height))
        image = self._model_transform(image=np.array(crop))["image"]
        return image.unsqueeze(0)

    def _get_pred_(self, input_image) -> np.ndarray:
        """Box-relative predictions of shape (num_points, 2)."""
        self.model.eval()
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            prediction = self.model(input_image.to(device))
        return prediction.reshape(self.num_points, 2).cpu().numpy()

    @staticmethod
    def _displayable(image):
        """PIL image or normalized CHW tensor -> HWC array for imshow."""
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).cpu().numpy()
            return np.clip(image * _STD + _MEAN, 0, 1)
        return np.asarray(image)

    def _show(self, image, points):
        plt.imshow(self._displayable(image))
        plt.scatter(x=points[:, 0], y=points[:, 1], s=1, color="red")
        plt.show()

    def _show_pair(self, image, label_points, pred_points):
        image = self._displayable(image)
        fig, (ax1, ax2) = plt.subplots(1, 2)
        for ax, points, title in ((ax1, label_points, "True value"),
                                  (ax2, pred_points, "Predict")):
            ax.imshow(image)
            ax.scatter(x=points[:, 0], y=points[:, 1], s=1, color="red")
            ax.set_title(title)
        plt.show()
