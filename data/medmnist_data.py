from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import medmnist
import torchvision.transforms as T
from medmnist import INFO
from torch.utils.data import DataLoader

from .optical_corruptions import RandomOpticsAugment, build_eval_corruption_transform


@dataclass
class DatasetMetadata:
    data_flag: str
    python_class: str
    task: str
    num_classes: int
    in_channels: int
    image_size: int
    labels: Dict[str, str]


def get_dataset_metadata(data_flag: str, image_size: int = 32) -> DatasetMetadata:
    info = INFO[data_flag]
    num_classes = len(info["label"])
    in_channels = int(info["n_channels"])
    return DatasetMetadata(
        data_flag=data_flag,
        python_class=info["python_class"],
        task=info["task"],
        num_classes=num_classes,
        in_channels=in_channels,
        image_size=image_size,
        labels=info["label"],
    )


def _build_transforms(
    metadata: DatasetMetadata,
    train: bool,
    optics_augment_prob: float = 0.0,
    corruption_name: Optional[str] = None,
    corruption_severity: int = 1,
):
    ops = [T.Resize((metadata.image_size, metadata.image_size))]

    if train:
        ops.extend(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=15),
            ]
        )
        if metadata.in_channels == 3:
            ops.append(T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02))

    ops.append(T.ToTensor())

    if train and optics_augment_prob > 0.0:
        ops.append(RandomOpticsAugment(probability=optics_augment_prob))

    eval_corruption = build_eval_corruption_transform(corruption_name, corruption_severity)
    if eval_corruption is not None:
        ops.append(eval_corruption)

    return T.Compose(ops)


def build_medmnist_loaders(
    data_flag: str,
    root: str,
    batch_size: int,
    image_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    optics_augment_prob: float = 0.0,
    corruption_name: Optional[str] = None,
    corruption_severity: int = 1,
) -> Tuple[DatasetMetadata, DataLoader, DataLoader, DataLoader]:
    metadata = get_dataset_metadata(data_flag, image_size=image_size)
    info = INFO[data_flag]
    dataset_cls = getattr(medmnist, info["python_class"])

    train_transform = _build_transforms(metadata, train=True, optics_augment_prob=optics_augment_prob)
    eval_transform = _build_transforms(
        metadata,
        train=False,
        corruption_name=corruption_name,
        corruption_severity=corruption_severity,
    )

    train_dataset = dataset_cls(root=root, split="train", transform=train_transform, download=True)
    val_dataset = dataset_cls(root=root, split="val", transform=eval_transform, download=True)
    test_dataset = dataset_cls(root=root, split="test", transform=eval_transform, download=True)

    loader_kwargs = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": pin_memory}
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return metadata, train_loader, val_loader, test_loader
