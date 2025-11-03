import torch
import torch.nn as nn
from transformers import AutoModel

class AttentionPoolingHead(nn.Module):
    def __init__(self, hidden_size, pool_hidden=128, num_labels=3, dropout=0.1):
        super().__init__()
        self.W_e = nn.Linear(hidden_size, pool_hidden)
        self.u = nn.Parameter(torch.randn(pool_hidden))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels)
        )

    def forward(self, h, attention_mask=None):
        # h: (batch, seq_len, hidden)
        e = torch.tanh(self.W_e(h))            # (b,seq,pool_hidden)
        scores = torch.matmul(e, self.u)       # (b,seq)
        if attention_mask is not None:
            # attention_mask: 1 for tokens to attend, 0 for pad
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        alphas = torch.softmax(scores, dim=1).unsqueeze(-1)  # (b,seq,1)
        v = (alphas * h).sum(dim=1)            # (b,hidden)
        logits = self.classifier(v)
        return logits, alphas.squeeze(-1)

class HybridTransformer(nn.Module):
    def __init__(self, backbone_name='bert-base-uncased', num_labels=3, dropout=0.1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size
        self.pool = AttentionPoolingHead(hidden_size=hidden, num_labels=num_labels, dropout=dropout)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        h = out.last_hidden_state  # (b,seq,hidden)
        logits, alphas = self.pool(h, attention_mask)
        return logits, alphas
