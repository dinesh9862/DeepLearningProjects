
import torch
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split

from src.config import (
    DATA_DIR,
    BATCH_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    RANDOM_SEED,
    DATA_SHUFFLE_SEED,
    DEVICE
)


def get_data_loaders(batch_size=BATCH_SIZE):
    """
    Download and prepare MNIST dataset.

    Returns:
        train_loader
        validation_loader
        test_loader
    """

    print("\nLoading MNIST dataset...")

    # Convert images into PyTorch tensors
    transform = transforms.ToTensor()

    # Load training dataset
    full_dataset = torchvision.datasets.MNIST(
        root=str(DATA_DIR),
        train=True,
        download=True,
        transform=transform
    )

    # Load test dataset
    test_dataset = torchvision.datasets.MNIST(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=transform
    )

    # Split training data into training and validation
    train_dataset, validation_dataset = random_split(
        full_dataset,
        [TRAIN_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    # Generator ensures repeatable training shuffle order
    generator = torch.Generator().manual_seed(
        DATA_SHUFFLE_SEED
    )

    # Training DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    # Validation DataLoader
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Testing DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Testing samples:", len(test_dataset))

    return train_loader, validation_loader, test_loader
