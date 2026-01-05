import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer
from sklearn.model_selection import train_test_split
import os

class GoEmotionsDataset(Dataset):
    """
    Dataset pour le jeu de données GoEmotions
    """
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.FloatTensor(label)
        }

def load_goemotions_data(file_path, test_size=0.2, val_size=0.1, random_state=42):
    """
    Charge et prépare les données GoEmotions
    
    Args:
        file_path (str): Chemin vers le fichier CSV
        test_size (float): Proportion de données pour le test
        val_size (float): Proportion de données pour la validation
        random_state (int): Graine aléatoire pour la reproductibilité
        
    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, emotion_columns)
    """
    # Charger les données
    df = pd.read_csv(file_path)
    
    # Définir les colonnes d'émotions (27 émotions)
    emotion_columns = [
        'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 
        'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
        'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
        'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
        'relief', 'remorse', 'sadness', 'surprise'
    ]
    
    # Extraire les textes et les étiquettes
    texts = df['text'].values
    labels = df[emotion_columns].values
    
    # Ajouter une colonne "neutre" (quand aucune émotion n'est présente)
    neutral_labels = (np.sum(labels, axis=1) == 0).astype(int)
    labels = np.hstack([labels, neutral_labels.reshape(-1, 1)])
    
    # Diviser les données en ensembles d'entraînement, de validation et de test
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size/(1-test_size), random_state=random_state
    )
    
    # Créer les datasets
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    train_dataset = GoEmotionsDataset(X_train, y_train, tokenizer)
    val_dataset = GoEmotionsDataset(X_val, y_val, tokenizer)
    test_dataset = GoEmotionsDataset(X_test, y_test, tokenizer)
    
    return train_dataset, val_dataset, test_dataset, emotion_columns + ['neutral']

def create_data_loaders(train_dataset, val_dataset, test_dataset, batch_size=16):
    """
    Crée les DataLoaders pour l'entraînement, la validation et le test
    
    Args:
        train_dataset: Dataset d'entraînement
        val_dataset: Dataset de validation
        test_dataset: Dataset de test
        batch_size (int): Taille du batch
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    
    return train_loader, val_loader, test_loader
