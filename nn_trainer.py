import csv
import torch
import torch.nn as nn
from torch.utils.data import Dataset, random_split, DataLoader
import pickle

class ChessMoveDataset(Dataset):
    def __init__(self, x, y):
        # X: (N, 200) tensor of move indices
        # y: (N,)     tensor of label indices
        self.x = x
        self.y = y

    def __len__(self):
        # number of examples
        return self.x.size(0)

    def __getitem__(self, idx):
        # return (input, label) for one example
        return self.x[idx], self.y[idx]

class ChessNet(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 embed_dim: int = 64,
                 hidden_dim: int = 128):
        super().__init__()
        # Turn move IDs (0..vocab_size-1) into vectors of size embed_dim
        self.embed = nn.Embedding(vocab_size, embed_dim)

        # "Middle layer"
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()

        # Output layer: one logit per possible move
        self.fc2 = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        """
        x: (batch_size, 200) of long indices
        returns: (batch_size, vocab_size) logits
        """
        # 1) Look up embeddings: (batch, 200, embed_dim)
        emb = self.embed(x)

        # 2) Collapse the 200 time steps into a single vector
        #    Here we just average them. Simple but works to start.
        pooled = emb.mean(dim=1)  # (batch, embed_dim)

        # 3) Middle layer
        h = self.relu(self.fc1(pooled))  # (batch, hidden_dim)

        # 4) Output layer
        logits = self.fc2(h)             # (batch, vocab_size)

        return logits


def read_data():
    moves_list = []
    labels = []
    with open("data/training_sets/training_set_1200.txt", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header row

        for row in reader:
            moves = row[:200]   # m1..m200
            label = row[200]    # final move

            moves_list.append(moves)
            labels.append(label)

    return moves_list, labels

def build_vocabulary(moves_list, labels):
    """ Maps labels to integers, since tensors only speak numbers """
    # 1. Collect all unique moves
    all_moves = set()

    for move in moves_list:
        all_moves.update(move)

    all_moves.update(labels)   # don’t forget label moves

    # 2. Give each move an ID
    move_list = sorted(all_moves)
    move_to_idx = {move: i for i, move in enumerate(move_list)}
    idx_to_move = {i: move for move, i in move_to_idx.items()}

    print("Number of unique moves (vocab size):", len(move_to_idx))
    return move_to_idx, idx_to_move

def encode_sequence(move_to_idx, seq):
    return [move_to_idx[m] for m in seq]

def build_tensors(move_list, move_to_idx):
    x_encoded = [encode_sequence(move_to_idx, seq) for seq in move_list]

    x = torch.tensor(x_encoded, dtype=torch.long)
    print("X shape:", x.shape)

    y_encoded = [move_to_idx[m] for m in labels]

    # Turn into a tensor: shape (num_samples,)
    y = torch.tensor(y_encoded, dtype=torch.long)
    print("y shape:", y.shape)
    return x, y

def train_validation_split_batches(dataset, batch_size):
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train

    train_dataset, validation_dataset = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()  # put in training mode (enables dropout, etc., if you add them later)
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for batch_X, batch_y in loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        # 1) Reset gradients
        optimizer.zero_grad()

        # 2) Forward pass
        logits = model(batch_X)              # (batch_size, vocab_size)

        # 3) Loss
        loss = criterion(logits, batch_y)    # batch_y: (batch_size,)

        # 4) Backprop
        loss.backward()

        # 5) Update weights
        optimizer.step()

        # Bookkeeping
        batch_size = batch_X.size(0)
        running_loss += loss.item() * batch_size

        preds = logits.argmax(dim=1)         # predicted class indices
        running_correct += (preds == batch_y).sum().item()
        running_total += batch_size

    epoch_loss = running_loss / running_total
    epoch_acc  = running_correct / running_total
    return epoch_loss, epoch_acc

def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            batch_size = batch_X.size(0)
            running_loss += loss.item() * batch_size

            preds = logits.argmax(dim=1)
            running_correct += (preds == batch_y).sum().item()
            running_total += batch_size

    epoch_loss = running_loss / running_total
    epoch_acc  = running_correct / running_total
    return epoch_loss, epoch_acc

move_list, labels = read_data()
move_to_idx, idx_to_move = build_vocabulary(move_list, labels)
with open("data/nn_training/1200_move_vocab.pkl", "wb") as f:
    pickle.dump({"move_to_idx": move_to_idx, "idx_to_move": idx_to_move}, f)
x, y = build_tensors(move_list, move_to_idx)

dataset = ChessMoveDataset(x, y)
training, validation = train_validation_split_batches(dataset, 64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ChessNet(vocab_size=len(move_to_idx)).to(device)

# Grab one batch
batch_X, batch_y = next(iter(training))
batch_X = batch_X.to(device)
batch_y = batch_y.to(device)

# Forward pass
logits = model(batch_X)

print("batch_X shape:", batch_X.shape)   # (batch_size, 200)
print("logits shape:", logits.shape)     # (batch_size, vocab_size)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Example: compute loss on that batch
loss = criterion(logits, batch_y)  # logits: (batch, vocab_size), batch_y: (batch,)
print("Initial loss:", loss.item())

best_val_loss = float('inf')
patience = 10
epochs_without_improvement = 0

for epoch in range(1, 1000 + 1):
    train_loss, train_acc = train_one_epoch(
        model, training, optimizer, criterion, device
    )
    val_loss, val_acc = eval_one_epoch(
        model, validation, criterion, device
    )

    print(
        f"Epoch {epoch:02d} | "
        f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
        f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0
        torch.save(model.state_dict(), "data/nn_training/best_chessnet.pt")
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print("Early stopping!")
            break