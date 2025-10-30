import csv
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
# Note: 'matrix' is deprecated; we will use 'array'
from math import pow
from collections import namedtuple
import math
import random
import os
import json

"""
This class does some initial training of a neural network for
predicting drawn digits. It can then be used to
train the network further by calling train() with any array of data or to predict
what a drawn digit is by calling predict().

The weights that define the neural network can be saved to a file, NN_FILE_PATH,
to be reloaded upon initilization.
"""
class OCR:
    LEARNING_RATE = 0.1
    WIDTH_IN_PIXELS = 20
    NN_FILE_PATH = 'nn.json'

    def __init__(self, num_hidden_nodes, data_matrix, data_labels, training_indices, use_file=True):
        self.sigmoid = np.vectorize(self._sigmoid_scalar)
        self.sigmoid_prime = np.vectorize(self._sigmoid_prime_scalar)
        self._use_file = use_file
        self.data_matrix = data_matrix
        self.data_labels = data_labels
        
        # Ensure we use the correct static variable
        if (not os.path.isfile(OCR.NN_FILE_PATH) or not use_file):
            print("No saved network found or 'use_file' is false. Training new network...")
            # Step 1: Initialize weights to small numbers
            self.theta1 = self._rand_initialize_weights(400, num_hidden_nodes)
            self.theta2 = self._rand_initialize_weights(num_hidden_nodes, 10)
            self.input_layer_bias = self._rand_initialize_weights(1, num_hidden_nodes)
            self.hidden_layer_bias = self._rand_initialize_weights(1, 10)

            # Train using sample data
            # FIX: Pass data as a list of dictionaries to match the format
            # that will be sent from the server.
            training_data = [
                {'y0': self.data_matrix[i], 'label': int(self.data_labels[i])} 
                for i in training_indices
            ]
            self.train(training_data)
            self.save()
            print("Training complete. Network saved to nn.json")
        else:
            print(f"Loading neural network from {OCR.NN_FILE_PATH}...")
            self._load()
            print("Network loaded successfully.")

    def _rand_initialize_weights(self, size_in, size_out):
        # FIX: Return a single numpy array, not a list of arrays.
        # This initializes weights to random values between -0.06 and +0.06
        return (np.random.rand(size_out, size_in) * 0.12) - 0.06

    # The sigmoid activation function. Operates on scalars.
    def _sigmoid_scalar(self, z):
        # Use np.exp for numerical stability with arrays, but math.e is fine
        return 1.0 / (1.0 + np.exp(-z))

    def _sigmoid_prime_scalar(self, z):
        # FIX: Call the scalar version of sigmoid
        return self._sigmoid_scalar(z) * (1.0 - self._sigmoid_scalar(z))

    def _draw(self, sample):
        # FIX: 'xrange' is 'range' in Python 3
        # FIX: 'zip' must be converted to 'list' for plt.imshow
        pixelArray = [sample[j:j+self.WIDTH_IN_PIXELS] for j in range(0, len(sample), self.WIDTH_IN_PIXELS)]
        plt.imshow(list(zip(*pixelArray)), cmap = cm.Greys_r, interpolation="nearest")
        plt.show()

    def train(self, training_data_array):
        for data in training_data_array:
            # --- Step 2: Forward propagation ---
            
            # Input layer (y0) to hidden layer (y1)
            # Reshape y0 into a column vector (400x1)
            y0 = np.array(data['y0']).reshape(400, 1) 
            
            # Calculate weighted sum for hidden layer
            # (25x400) @ (400x1) -> (25x1)
            sum1 = (self.theta1 @ y0) + self.input_layer_bias 
            y1 = self.sigmoid(sum1) # (25x1)

            # Hidden layer (y1) to output layer (y2)
            # (10x25) @ (25x1) -> (10x1)
            sum2 = (self.theta2 @ y1) + self.hidden_layer_bias
            y2 = self.sigmoid(sum2) # (10x1)

            # --- Step 3: Back propagation ---
            
            # Create target vector (10x1)
            actual_vals = np.zeros((10, 1))
            actual_vals[data['label']] = 1
            
            # Calculate errors
            output_errors = actual_vals - y2 # (10x1)
            # (25x10) @ (10x1) -> (25x1)
            hidden_errors = (self.theta2.T @ output_errors) * self.sigmoid_prime(sum1)

            # --- Step 4: Update weights ---
            
            # (10x1) @ (1x25) -> (10x25)
            self.theta2 += self.LEARNING_RATE * (output_errors @ y1.T)
            # (25x1) @ (1x400) -> (25x400)
            self.theta1 += self.LEARNING_RATE * (hidden_errors @ y0.T)
            
            self.hidden_layer_bias += self.LEARNING_RATE * output_errors
            self.input_layer_bias += self.LEARNING_RATE * hidden_errors

    def predict(self, test_data):
        # Reshape input data to a column vector (400x1)
        y0 = np.array(test_data).reshape(400, 1)

        # Forward propagation (same as in train)
        sum1 = (self.theta1 @ y0) + self.input_layer_bias
        y1 = self.sigmoid(sum1)

        sum2 = (self.theta2 @ y1) + self.hidden_layer_bias
        y2 = self.sigmoid(sum2) # (10x1)

        # Get the results as a 1D list
        results = y2.T.tolist()[0]
        # Find the index (digit) with the highest probability
        return results.index(max(results))

    def save(self):
        if not self._use_file:
            return

        # FIX: Convert numpy arrays directly to lists
        json_neural_network = {
            "theta1": self.theta1.tolist(),
            "theta2": self.theta2.tolist(),
            "b1": self.input_layer_bias.tolist(),
            "b2": self.hidden_layer_bias.tolist()
        }
        
        # Use the correct static variable
        with open(OCR.NN_FILE_PATH, 'w') as nnFile:
            json.dump(json_neural_network, nnFile)

    def _load(self):
        if not self._use_file:
            return

        # Use the correct static variable
        with open(OCR.NN_FILE_PATH) as nnFile:
            nn = json.load(nnFile)
            
        # FIX: Convert lists back into numpy arrays
        self.theta1 = np.array(nn['theta1'])
        self.theta2 = np.array(nn['theta2'])
        self.input_layer_bias = np.array(nn['b1'])
        self.hidden_layer_bias = np.array(nn['b2'])