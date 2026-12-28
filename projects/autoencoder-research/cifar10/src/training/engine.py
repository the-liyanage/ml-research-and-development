
import torch


def train_one_epoch(model, train_loader, optimizer, criterion, device):

    model.train()

    running_loss = 0.0

    for images, _ in train_loader:

        images = images.to(device)

        # Clear gradients from previous batch
        optimizer.zero_grad()

        # Forward pass
        reconstructed = model(images)

        # Calculate reconstruction loss
        loss = criterion(reconstructed, images)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Accumulate loss weighted by batch size
        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)

    return epoch_loss


def validate_one_epoch(model, val_loader, criterion, device):

    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        for images, _ in val_loader:

            images = images.to(device)

            # Forward pass
            reconstructed = model(images)

            # Calculate reconstruction loss
            loss = criterion(reconstructed, images)

            # Accumulate loss
            running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(val_loader.dataset)

    return epoch_loss

