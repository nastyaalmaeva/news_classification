import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from torch.utils.data import DataLoader, Subset
from src.model_bert_gru import BertGRU
from src.model_bert_lstm import BertLSTM
from src.model_bert_cnn import BertCNN
import pickle
import os

os.makedirs('../plots', exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open('../data/test_dataset.pkl', 'rb') as f:
    test_dataset = pickle.load(f)

test_subset = Subset(test_dataset, range(100))
test_loader = DataLoader(test_subset, batch_size=20, shuffle=False)

models = {
    'GRU': BertGRU(num_classes=5),
    'LSTM': BertLSTM(num_classes=5),
    'CNN': BertCNN(num_classes=5)
}

results = {}

for name, model in models.items():
    model_path = f'../models/bert_{name.lower()}.pt'

    if not os.path.exists(model_path):
        print(f'Error: {model_path} not found.')
        continue

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    results[name] = {
        'y_true': y_true,
        'y_pred': y_pred,
        'accuracy': accuracy_score(y_true, y_pred)
    }

if not results:
    print('No models loaded.')
    exit()

categories = ['comp.graphics', 'rec.autos', 'sci.space', 'soc.religion.christian', 'talk.politics.mideast']

plt.figure(figsize=(10, 6))
names = list(results.keys())
accuracies = [results[name]['accuracy'] for name in names]
bars = plt.bar(names, accuracies, color=['blue', 'orange', 'green'])
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.title('Model Comparison')
plt.ylim(0, 1)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f'{acc:.4f}', ha='center')
plt.savefig('../plots/accuracy_comparison.png', dpi=300)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, data) in enumerate(results.items()):
    cm = confusion_matrix(data['y_true'], data['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=categories, yticklabels=categories)
    axes[idx].set_title(f'{name} (acc: {data["accuracy"]:.4f})')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('True')

plt.tight_layout()
plt.savefig('../plots/confusion_matrices.png', dpi=300)
plt.close()

for name, data in results.items():
    print(f'\n{name} Classification Report:')
    print(classification_report(data['y_true'], data['y_pred'], target_names=categories))