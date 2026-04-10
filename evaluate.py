import torch
import os
import argparse
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset

from dataset import CSIDataset, get_transforms, load_mean_std
from model import get_model



# Metrics
def calculate_metrics(y_true, y_pred, num_classes):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    cm = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    accuracy = np.trace(cm) / np.sum(cm) * 100

    precisions, recalls, f1s = [], [], []

    for i in range(num_classes):
        tp = cm[i][i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "precision": np.mean(precisions) * 100,
        "recall": np.mean(recalls) * 100,
        "f1": np.mean(f1s) * 100,
        "cm": cm
    }



# Evaluation
def evaluate(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    root_dir = r"C:\#Self Study\ECS-2\DataSet"
    dataset_names = args.dataset.split('+')

    test_datasets = []

    for name in dataset_names:
        path = os.path.join(root_dir, name)

        if not os.path.exists(path):
            print(f"Dataset not found: {path}")
            return None

        mean, std = load_mean_std(path)

        if os.path.exists(os.path.join(path, 'testLabels.csv')):
            test_datasets.append(
                CSIDataset(root_dir, name, mode='test',
                           transform=get_transforms(mean, std, False))
            )
        else:
            print(f"Warning: Using validation set for {name}")
            test_datasets.append(
                CSIDataset(root_dir, name, mode='validation',
                           transform=get_transforms(mean, std, False))
            )

    if len(dataset_names) > 1:
        test_dataset = ConcatDataset(test_datasets)
    else:
        test_dataset = test_datasets[0]

    print(f"Total samples: {len(test_dataset)}")

    
    # Number of classes
    all_labels = []

    if isinstance(test_dataset, ConcatDataset):
        for d in test_dataset.datasets:
            all_labels.extend([label for _, label in d.data_list])
    else:
        all_labels = [label for _, label in test_dataset.data_list]

    num_classes = len(set(all_labels))
    print(f"Detected {num_classes} classes")

    
    # Model
    model = get_model(num_classes=num_classes, pretrained=False, in_channels=1)

    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    model = model.to(device)
    model.eval()

    
    # DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    
    # Inference
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    
    # Metrics
    metrics = calculate_metrics(all_targets, all_preds, num_classes)

    return metrics



# DEBUG FUNCTION (DO NOT RUN THIS, DEBUG PURPOSE ONLY)
def debug_evaluate():
    print("\n🔍 Running debug evaluation...\n")

    model = get_model(num_classes=6, pretrained=False, in_channels=1)

    x = torch.randn(2, 1, 52, 400)
    out = model(x)

    print(f"Input shape : {x.shape}")
    print(f"Output shape: {out.shape}")
    print("Debug OK ✅")



# Main
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, required=False)
    parser.add_argument('--model_path', type=str, required=False)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--debug', action='store_true')

    args = parser.parse_args()

    if args.debug:
        debug_evaluate()
    else:
        if not args.dataset or not args.model_path:
            print("❌ Provide --dataset and --model_path")
        else:
            metrics = evaluate(args)

            if metrics:
                print("\n----- Evaluation Results -----")
                print(f"Accuracy : {metrics['accuracy']:.2f}%")
                print(f"Precision: {metrics['precision']:.2f}%")
                print(f"Recall   : {metrics['recall']:.2f}%")
                print(f"F1 Score : {metrics['f1']:.2f}%")

                print("\nConfusion Matrix:")
                print(metrics["cm"])