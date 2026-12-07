import torch.nn as nn

from src.config import (
    INPUT_SIZE,
    HIDDEN_SIZE_1,
    HIDDEN_SIZE_2,
    NUM_CLASSES
)


class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        # Flatten 28 x 28 images into 784 values

        self.flatten = nn.Flatten()

        #Feed-Forward Neural Network
        self.layers = nn.Sequential(

            #Input layer to hidden layer 1
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE_1),
            nn.ReLU(),

            #Hidden layer 1 to hidden layer 2
            nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2),
            nn.ReLU(),

            #Hidden layer 2 to output layer
            nn.Linear(HIDDEN_SIZE_2, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.flatten(x)

        output = self.layers(x)

        return output