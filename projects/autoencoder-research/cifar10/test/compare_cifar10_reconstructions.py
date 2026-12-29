
from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from training.dataset import get_cifar10_loaders
from models.fc_autoencoder import FCAutoencoder
from models.cnn_autoencoder import CNNAutoencoder



# Configuration


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

NUM_IMAGES = 8

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FC_CHECKPOINT = CHECKPOINT_DIR / "fc_cifar10_latest.pth"
CNN_CHECKPOINT = CHECKPOINT_DIR / "cnn_cifar10_latest.pth"



# Load test dataset


_, _, test_loader = get_cifar10_loaders()

images, labels = next(iter(test_loader))

images = images[:NUM_IMAGES].to(DEVICE)



# Initialize models


fc_model = FCAutoencoder().to(DEVICE)
cnn_model = CNNAutoencoder().to(DEVICE)



# Load checkpoints

fc_checkpoint = torch.load(
    FC_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

cnn_checkpoint = torch.load(
    CNN_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

fc_model.load_state_dict(fc_checkpoint["model_state_dict"])
cnn_model.load_state_dict(cnn_checkpoint["model_state_dict"])


print("FC checkpoint epoch:", fc_checkpoint["epoch"])
print("CNN checkpoint epoch:", cnn_checkpoint["epoch"])



# Reconstruction


fc_model.eval()
cnn_model.eval()

with torch.no_grad():

    fc_reconstructed = fc_model(images)
    cnn_reconstructed = cnn_model(images)


# Move tensors to CPU for plotting

original = images.cpu()
fc_output = fc_reconstructed.cpu()
cnn_output = cnn_reconstructed.cpu()



# Absolute reconstruction errors


fc_error = torch.abs(original - fc_output)
cnn_error = torch.abs(original - cnn_output)



# Visualize


fig, axes = plt.subplots(
    NUM_IMAGES,
    5,
    figsize=(12, 2.5 * NUM_IMAGES)
)

row_titles = [
    "Original",
    "FC",
    "CNN",
    "FC Error",
    "CNN Error"
]

for i in range(NUM_IMAGES):

    # Original
    axes[i, 0].imshow(original[i].permute(1, 2, 0))
    axes[i, 0].set_title("Original")

    # FC
    axes[i, 1].imshow(fc_output[i].permute(1, 2, 0))
    axes[i, 1].set_title("FC")

    # CNN
    axes[i, 2].imshow(cnn_output[i].permute(1, 2, 0))
    axes[i, 2].set_title("CNN")

    # FC error
    axes[i, 3].imshow(
        fc_error[i].permute(1, 2, 0),
        cmap="hot",
        vmin=0,
        vmax=0.5
    )
    axes[i, 3].set_title("FC Error")

    # CNN error
    axes[i, 4].imshow(
        cnn_error[i].permute(1, 2, 0),
        cmap="hot",
        vmin=0,
        vmax=0.5
    )
    axes[i, 4].set_title("CNN Error")

    for j in range(5):
        axes[i, j].axis("off")


plt.tight_layout()

output_path = RESULTS_DIR / "cifar10_fc_vs_cnn_comparison.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Comparison saved to:", output_path)
