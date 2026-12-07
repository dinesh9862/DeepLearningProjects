import torch

def evaluate_model(model, data_loader, device):

    """
    Evaluate the model and calculate classification accuracy.

    Returns:
        Accuracy percentage

    """

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in data_loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # GET Predictions
            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            #Count Correct predictions
            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    accuracy = 100.0 * correct / total

    return accuracy