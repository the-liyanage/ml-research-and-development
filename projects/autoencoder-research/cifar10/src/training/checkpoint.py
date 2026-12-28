
from pathlib import Path
import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss,
    checkpoint_path
):
    checkpoint_path = Path(checkpoint_path)

    # Ensure the checkpoint directory exists
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Collect the complete training state
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss
    }

    # Save checkpoint to disk
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    model,
    optimizer,
    checkpoint_path,
    device
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Restore model parameters
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Restore optimizer state
    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # Continue from the next epoch
    start_epoch = checkpoint["epoch"] + 1

    return start_epoch, checkpoint
