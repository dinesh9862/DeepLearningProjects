
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATES,
    BATCH_SIZE,
    OUTPUT_DIR,
    RANDOM_SEED
)

from src.datasets.mnist_data import get_data_loaders
from src.models.neural_network import NeuralNetwork
from src.engine.trainer import train_model
from src.engine.evaluator import evaluate_model


# ============================================================
# 1. INITIAL SETUP
# ============================================================

def main():

    print("\n==========================================")
    print("EXPERIMENT 1: FEED-FORWARD NEURAL NETWORK")
    print("==========================================")

    # Set random seed
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    print("PyTorch Version:", torch.__version__)
    print("Selected Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # ========================================================
    # 2. DISPLAY MODEL ARCHITECTURE
    # ========================================================

    model = NeuralNetwork().to(DEVICE)

    print("\nNeural Network Architecture:")
    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal Trainable Parameters:", total_parameters)

    # ========================================================
    # 3. LOSS FUNCTION
    # ========================================================

    criterion = nn.CrossEntropyLoss()

    # ========================================================
    # 4. LEARNING RATE EXPERIMENTS
    # ========================================================

    results = {}

    best_accuracy = -1.0
    best_learning_rate = None
    best_model_state = None
    test_loader = None

    for lr in LEARNING_RATES:

        print("\n==========================================")
        print("STARTING EXPERIMENT")
        print("Learning Rate:", lr)
        print("==========================================")

        # Reset model initialization for a fair comparison
        torch.manual_seed(RANDOM_SEED)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RANDOM_SEED)

        # Get fresh loaders so each learning rate starts
        # with the same training shuffle sequence
        train_loader, val_loader, test_loader = get_data_loaders(
            batch_size=BATCH_SIZE
        )

        # Create a new model
        model = NeuralNetwork().to(DEVICE)

        # Create optimizer
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr
        )

        training_losses = []
        validation_accuracies = []

        # ====================================================
        # 5. TRAINING LOOP
        # ====================================================

        for epoch in range(EPOCHS):

            # Train for one epoch
            train_loss = train_model(
                model,
                train_loader,
                criterion,
                optimizer,
                DEVICE
            )

            # Evaluate on validation dataset
            val_accuracy = evaluate_model(
                model,
                val_loader,
                DEVICE
            )

            training_losses.append(train_loss)
            validation_accuracies.append(val_accuracy)

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"| Loss: {train_loss:.4f} "
                f"| Validation Accuracy: {val_accuracy:.2f}%"
            )

        # Store experiment results
        results[lr] = {
              "loss": training_losses,
            "accuracy": validation_accuracies
        }

        final_val_accuracy = validation_accuracies[-1]

        # Select the best model using validation accuracy
        if final_val_accuracy > best_accuracy:

            best_accuracy = final_val_accuracy
            best_learning_rate = lr

            # Keep a separate copy of the best model weights
            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    # ========================================================
    # 6. DISPLAY COMPARISON RESULTS
    # ========================================================

    print("\n==========================================")
    print("LEARNING RATE COMPARISON")
    print("==========================================")

    for lr in LEARNING_RATES:

        print(
            f"Learning Rate: {lr} "
            f"| Final Loss: {results[lr]['loss'][-1]:.4f} "
            f"| Validation Accuracy: "
            f"{results[lr]['accuracy'][-1]:.2f}%"
        )

    print("\nBest Learning Rate:", best_learning_rate)
    print("Best Validation Accuracy:", f"{best_accuracy:.2f}%")

    # ========================================================
    # 7. SAVE BEST MODEL
    # ========================================================

    best_model = NeuralNetwork().to(DEVICE)

    best_model.load_state_dict(best_model_state)

    model_path = OUTPUT_DIR / "best_neural_network.pth"

    torch.save(
        best_model.state_dict(),
        model_path
    )

    print("\nBest model saved to:", model_path)

    # ========================================================
    # 8. PLOT TRAINING LOSS
    # ========================================================

    plt.figure(figsize=(9, 5))

    for lr in LEARNING_RATES:

        plt.plot(
            range(1, EPOCHS + 1),
            results[lr]["loss"],
            marker="o",
            label=f"Learning Rate = {lr}"
        )

    plt.title("Training Loss for Different Learning Rates")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.xticks(range(1, EPOCHS + 1))
    plt.legend()
    plt.grid(True)

    graph_path = OUTPUT_DIR / "learning_rate_comparison.png"

    plt.savefig(graph_path, dpi=300, bbox_inches="tight")

    print("Training graph saved to:", graph_path)

    plt.show()

    # ========================================================
    # 9. FINAL TESTING
    # ========================================================

    print("\n==========================================")
    print("FINAL MODEL TESTING")
    print("==========================================")

    test_accuracy = evaluate_model(
        best_model,
        test_loader,
        DEVICE
    )

    print("Best Learning Rate:", best_learning_rate)
    print("Best Validation Accuracy:", f"{best_accuracy:.2f}%")
    print("Final Test Accuracy:", f"{test_accuracy:.2f}%")

    print("\n==========================================")
    print("EXPERIMENT 1 COMPLETED SUCCESSFULLY")
    print("==========================================")


# ============================================================
# 10. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
