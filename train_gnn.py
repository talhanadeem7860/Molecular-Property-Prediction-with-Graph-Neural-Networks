import torch
import networkx as nx
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_networkx

# --- 1. Load and Prepare the Dataset ---

print("[INFO] Loading the MUTAG dataset...")
# Load the MUTAG dataset, a benchmark for graph classification
dataset = TUDataset(root='.', name='MUTAG').shuffle()


print(f"Dataset: {dataset.name}")
print(f"Number of graphs: {len(dataset)}")
print(f"Number of features per node: {dataset.num_node_features}")
print(f"Number of classes (labels): {dataset.num_classes}")


# Split data into training and testing sets (80/20 split)
train_size = int(len(dataset) * 0.8)
train_dataset = dataset[:train_size]
test_dataset = dataset[train_size:]

print(f"Training set size: {len(train_dataset)}")
print(f"Test set size: {len(test_dataset)}")

# Create DataLoaders to handle batching of graphs
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


# --- 2. Build the Graph Neural Network (GNN) Model ---

class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, 64)
        # A final linear layer for classification
        self.linear = torch.nn.Linear(64, num_classes)

    def forward(self, data):

        x, edge_index, batch = data.x, data.edge_index, data.batch

        # 1. GCN layers with ReLU activation
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.conv3(x, edge_index)

        # 2. Global pooling layer to get a graph-level embedding
        x = global_mean_pool(x, batch)  

        # 3. Apply a final linear layer for classification
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.linear(x)
        
        return x

# --- 3. Training and Evaluation ---

# Set up device, model, optimizer, and loss function
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n[INFO] Using device: {device}")

model = GCN(dataset.num_node_features, dataset.num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

def train():
    """Performs one epoch of training."""
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(train_loader.dataset)

def test(loader):
    """Evaluates the model on a given dataset."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data)
            pred = out.argmax(dim=1)
            correct += int((pred == data.y).sum())
            total += data.num_graphs
    return correct / total

# --- Main Training Loop ---
print("[INFO] Starting model training...")
for epoch in range(1, 101):
    train_loss = train()
    train_acc = test(train_loader)
    test_acc = test(test_loader)
    if epoch % 10 == 0:
        print(f"Epoch: {epoch:03d}, Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")

print("[INFO] Training complete.")


# Get the first graph in the dataset
data = dataset[0]

# Convert the PyG graph to a NetworkX graph
g = to_networkx(data, to_undirected=True)

# Draw the graph
plt.figure(figsize=(8, 8))
plt.title("Visualization of a Molecule Graph from the MUTAG Dataset")
nx.draw(g, with_labels=True, node_color='skyblue', node_size=500, font_size=10)
plt.show()