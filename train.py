import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import numpy as np

from dataset import CSIDataset, get_transforms, load_mean_std
from model import get_model



# Balanced Sampler
def get_balanced_sampler(dataset):
    targets = []

    if isinstance(dataset, ConcatDataset):
        for d in dataset.datasets:
            targets.extend([label for _, label in d.data_list])
    else:
        targets = [label for _, label in dataset.data_list]

    targets = np.array(targets)
    class_counts = np.bincount(targets)
    class_weights = 1.0 / class_counts

    sample_weights = class_weights[targets]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )



# Train Function
def train(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    root_dir = r"C:\#Self Study\ECS-2\DataSet"
    dataset_names = args.dataset.split('+')

    train_datasets = []
    val_datasets = []

    for name in dataset_names:
        path = os.path.join(root_dir, name)

        if not os.path.exists(path):
            print(f"Dataset not found: {path}")
            return

        mean, std = load_mean_std(path)

        train_datasets.append(
            CSIDataset(root_dir, name, mode='train',
                       transform=get_transforms(mean, std, True))
        )

        val_datasets.append(
            CSIDataset(root_dir, name, mode='validation',
                       transform=get_transforms(mean, std, False))
        )

    # Combine datasets
    if len(dataset_names) > 1:
        train_dataset = ConcatDataset(train_datasets)
        val_dataset = ConcatDataset(val_datasets)
        print(f"Using combined datasets: {dataset_names}")
    else:
        train_dataset = train_datasets[0]
        val_dataset = val_datasets[0]

    
    # Classes
    all_labels = []

    if isinstance(train_dataset, ConcatDataset):
        for d in train_dataset.datasets:
            all_labels.extend([label for _, label in d.data_list])
    else:
        all_labels = [label for _, label in train_dataset.data_list]

    num_classes = len(set(all_labels))
    print(f"Detected {num_classes} classes")

    
    # Loaders
    sampler = get_balanced_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    
    # Model
    model = get_model(num_classes=num_classes, pretrained=False, in_channels=1)
    model = model.to(device)

    
    # Loss + Optimizer (Adam)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
    )

    best_acc = 0.0
    patience = 20
    min_delta = 0.2
    no_improve = 0

    os.makedirs("checkpoints", exist_ok=True)

    print(f"Training for up to {args.epochs} epochs...")

    for epoch in range(args.epochs):

        #Train
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total

        #Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total

        print(f"Epoch {epoch+1}: "
              f"Train Loss {train_loss:.4f}, Train Acc {train_acc:.2f}% | "
              f"Val Loss {val_loss:.4f}, Val Acc {val_acc:.2f}%")

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"LR: {current_lr:.6f}")

        # ---- Save Best ----
        if val_acc > best_acc + min_delta:
            best_acc = val_acc
            no_improve = 0

            save_name = "_".join(dataset_names)
            save_path = os.path.join("checkpoints", f"{save_name}_best.pth")

            torch.save(model.state_dict(), save_path)
            print(f"Saved best model → {save_path}")

        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break



# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0001)

    args = parser.parse_args()

    train(args)