import os
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm


def compute_mean_std(dataset_path):
    """
    Computes mean and std over ALL images in dataset folder.
    Matches your pipeline:
    - grayscale
    - ToTensor() scaling [0,1]
    """

    transform = transforms.ToTensor()

    image_files = [
        f for f in os.listdir(dataset_path)
        if f.endswith(".png")
    ]

    if len(image_files) == 0:
        raise ValueError(f"No PNG images found in {dataset_path}")

    print(f"Found {len(image_files)} images")

    total_sum = 0.0
    total_sq_sum = 0.0
    total_pixels = 0

    for img_name in tqdm(image_files):
        img_path = os.path.join(dataset_path, img_name)

        with Image.open(img_path) as img:
            img = img.convert('L')  
            tensor = transform(img)  

        total_sum += tensor.sum()
        total_sq_sum += (tensor ** 2).sum()
        total_pixels += tensor.numel()

    mean = total_sum / total_pixels
    std = torch.sqrt(total_sq_sum / total_pixels - mean ** 2)

    return mean.item(), std.item()


if __name__ == "__main__":

    # Dataset Path
    dataset_path = r"C:\#Self Study\ECS-2\DataSet\MY_P"

    mean, std = compute_mean_std(dataset_path)

    print("\n===== RESULT =====")
    print(f"Mean: {mean}")
    print(f"Std : {std}")

    save_path = os.path.join(dataset_path, "meanStd.csv")

    with open(save_path, "w") as f:
        f.write(f"{mean}\n{std}\n")

    print(f"Saved → {save_path} ✅")