import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from src.model_bert_lstm import BertLSTM
import pickle
import os

os.makedirs('../models', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device: {device}')

with open('../data/train_dataset.pkl', 'rb') as f:
    train_dataset = pickle.load(f)

with open('../data/test_dataset.pkl', 'rb') as f:
    test_dataset = pickle.load(f)

train_subset = Subset(train_dataset, range(500))
test_subset = Subset(test_dataset, range(100))

train_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_subset, batch_size=8, shuffle=False)

model = BertLSTM(num_classes=5).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(5):
    model.train()
    total_loss = 0

    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += len(labels)

    accuracy = correct / total
    print(f'epoch {epoch + 1}/5, loss: {total_loss / len(train_loader):.4f}, accuracy: {accuracy:.4f}')

torch.save(model.state_dict(), '../models/bert_lstm.pt')
print('model saved')