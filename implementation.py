import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# A simple implementation of a decentralized neural network training simulation
# inspired by the decentralized nature of Web 3.0.

class DecentralizedNode:
    def __init__(self, model, data, target, lr=0.01):
        self.model = model
        self.data = data
        self.target = target
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def local_update(self):
        self.model.train()
        self.optimizer.zero_grad()
        output = self.model(self.data)
        loss = self.criterion(output, self.target)
        loss.backward()
        self.optimizer.step()
        return self.model.state_dict(), loss.item()

    def set_model_params(self, state_dict):
        self.model.load_state_dict(state_dict)

def average_weights(state_dicts):
    avg_state_dict = {}
    for key in state_dicts[0].keys():
        avg_state_dict[key] = torch.mean(torch.stack([sd[key] for sd in state_dicts]), dim=0)
    return avg_state_dict

class SimpleModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.fc(x)

if __name__ == '__main__':
    # Simulate decentralized training with 3 nodes
    input_size = 2
    output_size = 1
    num_nodes = 3
    epochs = 10

    # Generate dummy data for each node
    np.random.seed(42)
    torch.manual_seed(42)
    nodes = []
    for _ in range(num_nodes):
        data = torch.tensor(np.random.rand(10, input_size), dtype=torch.float32)
        target = torch.tensor(np.random.rand(10, output_size), dtype=torch.float32)
        model = SimpleModel(input_size, output_size)
        nodes.append(DecentralizedNode(model, data, target))

    # Decentralized training
    for epoch in range(epochs):
        state_dicts = []
        losses = []
        for node in nodes:
            state_dict, loss = node.local_update()
            state_dicts.append(state_dict)
            losses.append(loss)
        
        # Aggregate weights
        avg_state_dict = average_weights(state_dicts)
        
        # Update all nodes with the averaged weights
        for node in nodes:
            node.set_model_params(avg_state_dict)

        print(f"Epoch {epoch+1}, Losses: {losses}")