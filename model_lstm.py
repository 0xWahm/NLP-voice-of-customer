import os
import time
import torch
import torch.nn as nn
from collections import Counter
from torch.nn.utils.rnn import pack_padded_sequence

from evaluate import save_results
from preprocessing import load_text

NAME = "lstm"
LINE = "=" * 50

# Settings
MAX_LEN = 150
EPOCHS = 8
BATCH_SIZE = 64

torch.manual_seed(42)

# 1. Load data
X_train, y_train, X_test, y_test, classes = load_text()

# 2. Create vocabulary (from the training text only)
words = Counter(
    word for text in X_train for word in text.split()
)

vocab = {
    word: i + 2
    for i, (word, count) in enumerate(words.most_common(20000))
    if count >= 2
}

# 3. Convert text into numbers (padding at the end, we also keep each text's real length)
def encode(texts):
    data = []
    lengths = []

    for text in texts:
        ids = [vocab.get(w, 1) for w in text.split()[:MAX_LEN]]
        lengths.append(max(len(ids), 1))
        ids = ids + [0] * (MAX_LEN - len(ids))
        data.append(ids)

    return torch.tensor(data), torch.tensor(lengths)


Xtr, Ltr = encode(X_train)
Xte, Lte = encode(X_test)
ytr = torch.tensor(y_train)

# 4. Keep 10% of the training data as a validation set (used to pick the best epoch)
perm = torch.randperm(len(Xtr))
val_idx = perm[:len(Xtr) // 10]
train_idx = perm[len(Xtr) // 10:]

# 5. Build the bidirectional LSTM model
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(len(vocab) + 2, 100, padding_idx=0)
        self.lstm = nn.LSTM(100, 128, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, len(classes))

    def forward(self, x, lengths):
        x = self.embedding(x)
        x = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(x)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(self.dropout(hidden))


model = LSTMModel()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss()


def predict(X, L):
    model.eval()
    result = []

    with torch.no_grad():
        for i in range(0, len(X), 256):
            output = model(X[i:i + 256], L[i:i + 256])
            result.extend(output.argmax(1).tolist())

    return result


# 6. Train model (keep the epoch with the best validation accuracy)
best_acc = 0
best_state = None

start = time.time()

for epoch in range(EPOCHS):

    model.train()
    order = train_idx[torch.randperm(len(train_idx))]

    for i in range(0, len(order), BATCH_SIZE):

        batch = order[i:i + BATCH_SIZE]

        optimizer.zero_grad()

        output = model(Xtr[batch], Ltr[batch])
        loss = loss_function(output, ytr[batch])

        loss.backward()
        optimizer.step()

    val_pred = predict(Xtr[val_idx], Ltr[val_idx])
    val_acc = (torch.tensor(val_pred) == ytr[val_idx]).float().mean().item()
    print(f"Epoch {epoch + 1}/{EPOCHS}, Validation accuracy: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

train_time = time.time() - start

# 7. Predict on the test set with the best epoch
model.load_state_dict(best_state)
pred = predict(Xte, Lte)

# 8. Report + save results through evaluate.py
print()
save_results(NAME, y_test, pred, train_time, classes)

# 9. Save the model (vocab and max_len are needed by app.py)
os.makedirs("models", exist_ok=True)
torch.save(
    {"state_dict": model.state_dict(), "vocab": vocab, "max_len": MAX_LEN},
    f"models/{NAME}.pt",
)
print(f"Saved: models/{NAME}.pt")
