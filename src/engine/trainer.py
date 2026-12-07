
import torch


def train_model(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):
    """
    Train the neural network for one epoch.

    Returns:
        Average training loss
    """

    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:

        # Move data to GPU or CPU
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Accumulate loss
        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    average_loss = total_loss / total_samples

    return average_loss
