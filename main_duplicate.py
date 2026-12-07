
# ============================================================
# EXPERIMENT 1: UNDERSTANDING A FEED-FORWARD NEURAL NETWORK
# Dataset: MNIST (Handwritten Digit Classification)
# Framework: PyTorch
# ============================================================

# 1. IMPORT REQUIRED LIBRARIES

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split


# 2. CHECK DEVICE (GPU OR CPU)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n====================================")
print("EXPERIMENT 1: FEED-FORWARD NEURAL NETWORK")
print("====================================")

print("PyTorch Version:", torch.__version__)
print("Selected Device:", device)

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))


# 3. LOAD THE MNIST DATASET

print("\nDownloading / Loading MNIST Dataset...")

transform = transforms.ToTensor()

full_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Split training data into training and validation sets
train_dataset, val_dataset = random_split(
    full_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)

print("Training Samples:", len(train_dataset))
print("Validation Samples:", len(val_dataset))
print("Testing Samples:", len(test_dataset))


# 4. CREATE DATA LOADERS

BATCH_SIZE = 64

def create_train_loader():
    generator = torch.Generator().manual_seed(123)

    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)


# 5. DESIGN THE NEURAL NETWORK ARCHITECTURE

class NeuralNetwork(nn.Module):

    def __init__(self):
        super(NeuralNetwork, self).__init__()

        self.flatten = nn.Flatten()

        self.layers = nn.Sequential(

            # Input Layer: 784 neurons
            nn.Linear(784, 128),

            # Hidden Layer 1
            nn.ReLU(),

            nn.Linear(128, 64),

            # Hidden Layer 2
            nn.ReLU(),

            # Output Layer: 10 neurons
            nn.Linear(64, 10)
        )

    def forward(self, x):

        x = self.flatten(x)

        output = self.layers(x)

        return output


# 6. DISPLAY MODEL ARCHITECTURE AND PARAMETERS

model = NeuralNetwork().to(device)

print("\n====================================")
print("NEURAL NETWORK ARCHITECTURE")
print("====================================")

print(model)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nTotal Trainable Parameters:", total_parameters)


# 7. FUNCTION TO TRAIN AND EVALUATE THE MODEL

def run_experiment(learning_rate):

    print("\n====================================")
    print("Learning Rate:", learning_rate)
    print("====================================")

    # Set the same initialization for fair comparison
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Create a fresh model for each learning rate
    model = NeuralNetwork().to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_loader = create_train_loader()

    EPOCHS = 5

    history = []

    # TRAINING LOOP
    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for images, labels in train_loader:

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

            # Update weights
            optimizer.step()

            total_loss += loss.item() * images.size(0)

        average_loss = total_loss / len(train_dataset)

        history.append(average_loss)

        # VALIDATION
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)

                correct += (predicted == labels).sum().item()

        validation_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Training Loss: {average_loss:.4f} "
            f"Validation Accuracy: {validation_accuracy:.2f}%"
        )

    return model, history, validation_accuracy


# 8. EXPERIMENT WITH DIFFERENT LEARNING RATES

learning_rates = [0.1, 0.01, 0.001]

results = {}

best_accuracy = -1
best_model = None
best_learning_rate = None

for lr in learning_rates:

    trained_model, history, accuracy = run_experiment(lr)

    results[lr] = {
        "loss": history,
        "accuracy": accuracy
    }

    # Select the best model using validation accuracy
    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = trained_model
        best_learning_rate = lr


# 9. DISPLAY EXPERIMENT RESULTS

print("\n====================================")
print("LEARNING RATE COMPARISON")
print("====================================")

for lr in learning_rates:

    print(
        f"Learning Rate: {lr} | "
        f"Final Training Loss: {results[lr]['loss'][-1]:.4f} | "
        f"Validation Accuracy: {results[lr]['accuracy']:.2f}%"
    )

print("\nBest Learning Rate:", best_learning_rate)
print("Best Validation Accuracy:", f"{best_accuracy:.2f}%")


# 10. PLOT TRAINING LOSS

plt.figure(figsize=(9, 5))

for lr in learning_rates:

    plt.plot(
        range(1, 6),
        results[lr]["loss"],
        marker="o",
        label=f"Learning Rate = {lr}"
    )

plt.title("Training Loss for Different Learning Rates")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.xticks(range(1, 6))
plt.legend()
plt.grid(True)

plt.savefig("learning_rate_comparison.png")

plt.show()


# 11. FINAL TESTING ON UNSEEN TEST DATA

print("\n====================================")
print("FINAL MODEL TESTING")
print("====================================")

best_model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = best_model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

test_accuracy = 100 * correct / total

print("Best Learning Rate:", best_learning_rate)
print("Final Test Accuracy:", f"{test_accuracy:.2f}%")


# 12. SAVE THE BEST MODEL

torch.save(
    best_model.state_dict(),
    "best_neural_network.pth"
)

print("\nModel saved as best_neural_network.pth")

print("\n====================================")
print("EXPERIMENT 1 COMPLETED SUCCESSFULLY")
print("====================================")
