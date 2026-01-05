import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertConfig

class DistilBertForMultiLabelClassification(nn.Module):
    """
    Modèle DistilBERT pour la classification multi-label d'émotions
    """
    def __init__(self, num_labels=28, dropout=0.3):
        super(DistilBertForMultiLabelClassification, self).__init__()
        
        # Charger DistilBERT pré-entraîné
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Configuration du modèle
        config = DistilBertConfig.from_pretrained('distilbert-base-uncased')
        self.hidden_size = config.hidden_size
        
        # Couches de classification
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)
        
        # Initialisation des poids
        self._init_weights()
    
    def _init_weights(self):
        """Initialise les poids de la couche de classification"""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            input_ids (torch.Tensor): IDs des tokens
            attention_mask (torch.Tensor): Masque d'attention
            
        Returns:
            torch.Tensor: Logits pour chaque classe
        """
        # Passer à travers DistilBERT
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Utiliser la représentation du token [CLS]
        pooled_output = outputs.last_hidden_state[:, 0]
        
        # Appliquer le dropout et la couche de classification
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits
