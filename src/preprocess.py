import pandas as pd
from transformers import BertTokenizer
from sklearn.model_selection import train_test_split
import pickle
import os
from src.dataset import NewsDataset

os.makedirs('../data', exist_ok=True)

df = pd.read_csv('../data/newsgroups.csv')
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

X_train, X_test, y_train, y_test = train_test_split(
    df['text'].values,
    df['label'].values,
    test_size=0.2,
    random_state=42,
    stratify=df['label'].values
)

train_dataset = NewsDataset(X_train, y_train, tokenizer)
test_dataset = NewsDataset(X_test, y_test, tokenizer)

with open('../data/train_dataset.pkl', 'wb') as f:
    pickle.dump(train_dataset, f)

with open('../data/test_dataset.pkl', 'wb') as f:
    pickle.dump(test_dataset, f)

print(f'train: {len(train_dataset)}, test: {len(test_dataset)}')