# Text Classification with BERT + GRU/LSTM/CNN

Сравнение трёх архитектур для классификации текстов на основе BERT.

## Данные

20 Newsgroups, 5 категорий:
- comp.graphics
- rec.autos
- sci.space
- soc.religion.christian
- talk.politics.mideast

## Модели

| Модель | Архитектура |
|--------|-------------|
| BERT + GRU | BERT (заморожен) + GRU + Dense |
| BERT + LSTM | BERT (заморожен) + LSTM + Dense |
| BERT + CNN | BERT (заморожен) + 1D CNN + Dense |

## Результаты

### Accuracy (на 100 примерах)

| Модель | Accuracy |
|--------|----------|
| BERT + GRU | 0.85 |
| BERT + CNN | 0.83 |
| BERT + LSTM | 0.81 |

### Classification Report (BERT + GRU)

| Category | Precision | Recall | F1 |
|----------|-----------|--------|----|
| comp.graphics | 0.95 | 1.00 | 0.97 |
| rec.autos | 0.81 | 0.68 | 0.74 |
| sci.space | 0.71 | 0.83 | 0.77 |
| soc.religion.christian | 0.85 | 0.94 | 0.89 |
| talk.politics.mideast | 1.00 | 0.80 | 0.89 |

### Визуализация

![Accuracy Comparison](plots/accuracy_comparison.png)

![Confusion Matrices](plots/confusion_matrices.png)

## Запуск

```bash
pip install -r requirements.txt

python src/data.py - необязательно
python src/preprocess.py - необязательно

python src/train_bert_gru.py
python src/train_bert_lstm.py
python src/train_bert_cnn.py

python src/visualize.py