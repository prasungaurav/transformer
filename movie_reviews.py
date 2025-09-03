import torch
import torch.nn as nn
import math
from transformers import AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# 1. Load IMDB dataset
# -----------------------------
dataset = load_dataset("imdb")

# -----------------------------
# 2. Tokenizer (BERT)
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def encode_data(texts, labels, max_len=128):
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    labels = torch.tensor(labels)
    return TensorDataset(input_ids, attention_mask, labels)

# Prepare DataLoaders
train_dataset = encode_data(list(dataset["train"]["text"]), list(dataset["train"]["label"]))
test_dataset = encode_data(list(dataset["test"]["text"]), list(dataset["test"]["label"]))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# -----------------------------
# 3. Input Embedding
# -----------------------------
class InputEmbedding(nn.Module):
    def __init__(self, d_model:int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

# -----------------------------
# 4. Positional Encoding
# -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

# -----------------------------
# 5. Transformer Encoder Classifier
# -----------------------------
class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=128, max_len=5000, dim_feedforward=512,
                 nhead=8, num_layer=6, num_classes=2, dropout=0.1):
        super().__init__()
        self.embedding = InputEmbedding(d_model, vocab_size)
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layer)
        self.fc_out = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        x = self.embedding(x)
        x = self.positional_encoding(x)

        if attention_mask is not None:
            # Convert mask: 1 -> keep, 0 -> ignore
            key_padding_mask = attention_mask == 0
            x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        else:
            x = self.encoder(x)

        x = self.dropout(x)
        x = x.mean(dim=1)  # mean pooling
        x = self.fc_out(x)
        return x

# -----------------------------
# 6. Initialize model
# -----------------------------
vocab_size = tokenizer.vocab_size
model = EncoderClassifier(vocab_size=vocab_size, d_model=128, num_layer=2)
print(model)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# 7. Training loop
# -----------------------------
# -----------------------------
# 7. Training + Evaluation loop
# -----------------------------
num_epochs = 7
for epoch in range(num_epochs):
    # ---- Training ----
    model.train()
    total_loss = 0
    for batch_ids, batch_mask, batch_labels in train_loader:
        batch_ids, batch_mask, batch_labels = (
            batch_ids.to(device),
            batch_mask.to(device),
            batch_labels.to(device),
        )
        optimizer.zero_grad()
        outputs = model(batch_ids, attention_mask=batch_mask)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # ---- Evaluation ----
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_ids, batch_mask, batch_labels in test_loader:
            batch_ids, batch_mask, batch_labels = (
                batch_ids.to(device),
                batch_mask.to(device),
                batch_labels.to(device),
            )
            outputs = model(batch_ids, attention_mask=batch_mask)
            predicted = torch.argmax(outputs, dim=1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

    accuracy = correct / total

    # ---- Print both ----
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.4f}")


# -----------------------------
# 8. Save model
# -----------------------------
torch.save(model, "full_model.pt")          # full model
torch.save(model.state_dict(), "model_weights.pt")  # weights only

# -----------------------------
# 10. Small demo forward pass
# -----------------------------
new_text = ["This movie was amazing!"]
encoded = tokenizer(
    new_text,
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors="pt"
)
input_ids_new = encoded["input_ids"].to(device)
mask_new = encoded["attention_mask"].to(device)

outputs = model(input_ids_new, attention_mask=mask_new)
predictions_new = torch.argmax(outputs, dim=1)
print("Predicted label:", predictions_new.item())
