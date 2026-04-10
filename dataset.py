import os
import csv
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image



# Augmentations
class RandomCircularShift:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            width = img.shape[-1]
            shift = random.randint(0, width - 1)
            return torch.roll(img, shifts=shift, dims=-1)
        return img


class AddGaussianNoise:
    def __init__(self, std=0.01):
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std



# Load mean/std
def load_mean_std(dataset_path):
    csv_path = os.path.join(dataset_path, "meanStd.csv")

    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        rows = [row for row in reader if len(row) > 0]

    mean = float(rows[0][0])
    std = float(rows[1][0])

    return mean, std



# Dataset
class CSIDataset(Dataset):
    def __init__(self, root_dir, dataset_name, mode='train',
                 transform=None, target_transform=None):

        self.dataset_path = os.path.join(root_dir, dataset_name)

        csv_file_map = {
            "train": "trainLabels.csv",
            "validation": "validationLabels.csv",
            "test": "testLabels.csv"
        }

        csv_path = os.path.join(self.dataset_path, csv_file_map[mode])

        self.data_list = []

        with open(csv_path, 'r') as f:
            reader = csv.reader(f)

            first_row = next(reader, None)

            if first_row and first_row[1].isdigit():
                self.data_list.append((first_row[0], int(first_row[1])))

            for row in reader:
                if len(row) >= 2:
                    self.data_list.append((row[0], int(row[1])))

        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_base_name, label = self.data_list[idx]
        img_path = os.path.join(self.dataset_path, f"{img_base_name}.png")

        with Image.open(img_path) as img:
            image = img.convert('L')

        if self.transform:
            image = self.transform(image)

        if self.target_transform:
            label = self.target_transform(label)

        return image, label



# Transforms (this fucker gave me headache)
def get_transforms(mean, std, is_train=True):
    base = [
        transforms.ToTensor(),
    ]

    if is_train:
        base.extend([
            RandomCircularShift(p=0.5),
            AddGaussianNoise(std=0.01),
        ])

    base.append(
        transforms.Normalize(mean=[mean], std=[std])
    )

    return transforms.Compose(base)



# Sampler
def create_weighted_sampler(dataset):
    labels = [label for _, label in dataset.data_list]
    class_counts = Counter(labels)

    weights = torch.DoubleTensor([
        1.0 / class_counts[label] for label in labels
    ])

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )



# Dataloaders 
def get_dataloaders(root_dir, dataset_name, batch_size=16, num_workers=2):

    dataset_path = os.path.join(root_dir, dataset_name)
    mean, std = load_mean_std(dataset_path)

    train_dataset = CSIDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        mode='train',
        transform=get_transforms(mean, std, True)
    )

    val_dataset = CSIDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        mode='validation',
        transform=get_transforms(mean, std, False)
    )

    test_dataset = CSIDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        mode='test',
        transform=get_transforms(mean, std, False)
    )

    train_sampler = create_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader