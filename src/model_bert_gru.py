import torch
import torch.nn as nn
from transformers import BertModel

class BertGRU(nn.Module):
    def __init__(self, num_classes=5, bert_name='bert-base-uncased', gru_hidden=128, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_name)
        self.bert.requires_grad_(False)

        self.gru = nn.GRU(
            input_size=768,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = bert_out.last_hidden_state

        gru_out, _ = self.gru(embeddings)
        pooled = torch.mean(gru_out, dim=1)

        return self.classifier(pooled)