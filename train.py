#import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import json
from datetime import datetime

from model import DistilBertForMultiLabelClassification
from rules import SymbolicRules

def train_model(
    train_loader, 
    val_loader, 
    emotion_columns, 
    num_epochs=5, 
    learning_rate=2e-5, 
    lambda_param=0.1,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    save_dir='./models',
    use_symbolic_rules=True
):
    """
    Entraîne le modèle avec ou sans règles symboliques
    
    Args:
        train_loader: DataLoader pour l'entraînement
        val_loader: DataLoader pour la validation
        emotion_columns (list): Liste des noms des émotions
        num_epochs (int): Nombre d'époques
        learning_rate (float): Taux d'apprentissage
        lambda_param (float): Poids de la pénalité symbolique
        device (str): Appareil d'exécution
        save_dir (str): Répertoire de sauvegarde
        use_symbolic_rules (bool): Utiliser les règles symboliques
        
    Returns:
        tuple: (modèle entraîné, historique d'entraînement)
    """
    # Créer le répertoire de sauvegarde s'il n'existe pas
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialiser le modèle
    model = DistilBertForMultiLabelClassification(num_labels=len(emotion_columns))
    model = model.to(device)
    
    # Initialiser les règles symboliques si demandé
    if use_symbolic_rules:
        symbolic_rules = SymbolicRules(emotion_columns, lambda_param)
    else:
        symbolic_rules = None
    
    # Définir la fonction de perte et l'optimiseur
    criterion = nn.BCEWithLogitsLoss().to(device) # Moved criterion to device
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Historique d'entraînement
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_symbolic_penalty': [],
        'val_symbolic_penalty': []
    }
    
    # Meilleur modèle basé sur la perte de validation
    best_val_loss = float('inf')
    best_model_path = os.path.join(save_dir, 'best_model.pth')
    
    # Boucle d'entraînement
    for epoch in range(num_epochs):
        # Phase d'entraînement
        model.train()
        train_loss = 0.0
        train_symbolic_penalty = 0.0
        
        train_progress = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch in train_progress:
            # Récupérer les données du batch
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Mettre à zéro les gradients
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            
            # Calculer la perte
            bce_loss = criterion(logits, labels)
            
            # Ajouter la pénalité symbolique si les règles sont utilisées
            if use_symbolic_rules and symbolic_rules:
                symbolic_penalty = symbolic_rules.compute_symbolic_penalty(logits)
                loss = bce_loss + lambda_param * symbolic_penalty
                train_symbolic_penalty += symbolic_penalty.item()
            else:
                loss = bce_loss
                symbolic_penalty = torch.tensor(0.0, device=device) # Ensure it's a tensor for consistency
            
            # Backward pass et optimisation
            loss.backward()
            optimizer.step()
            
            # Mettre à jour les statistiques
            train_loss += loss.item()
            train_progress.set_postfix({
                'loss': loss.item(),
                'bce': bce_loss.item(),
                'symbolic': symbolic_penalty.item()
            })
        
        # Calculer les moyennes pour l'entraînement
        train_loss /= len(train_loader)
        train_symbolic_penalty /= len(train_loader)
        
        # Phase de validation
        model.eval()
        val_loss = 0.0
        val_symbolic_penalty = 0.0
        
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for batch in val_progress:
                # Récupérer les données du batch
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Forward pass
                logits = model(input_ids, attention_mask)
                
                # Calculer la perte
                bce_loss = criterion(logits, labels)
                
                # Ajouter la pénalité symbolique si les règles sont utilisées
                if use_symbolic_rules and symbolic_rules:
                    symbolic_penalty = symbolic_rules.compute_symbolic_penalty(logits)
                    loss = bce_loss + lambda_param * symbolic_penalty
                    val_symbolic_penalty += symbolic_penalty.item()
                else:
                    loss = bce_loss
                    symbolic_penalty = torch.tensor(0.0, device=device) # Ensure it's a tensor for consistency
                
                # Mettre à jour les statistiques
                val_loss += loss.item()
                val_progress.set_postfix({
                    'loss': loss.item(),
                    'bce': bce_loss.item(),
                    'symbolic': symbolic_penalty.item()
                })
        
        # Calculer les moyennes pour la validation
        val_loss /= len(val_loader)
        val_symbolic_penalty /= len(val_loader)
        
        # Mettre à jour l'historique
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_symbolic_penalty'].append(train_symbolic_penalty)
        history['val_symbolic_penalty'].append(val_symbolic_penalty)
        
        # Afficher les statistiques de l'époque
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss:.4f}, Symbolic Penalty: {train_symbolic_penalty:.4f}')
        print(f'  Val Loss: {val_loss:.4f}, Symbolic Penalty: {val_symbolic_penalty:.4f}')
        
        # Sauvegarder le meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'lambda_param': lambda_param,
                'use_symbolic_rules': use_symbolic_rules
            }, best_model_path)
            print(f'  Saved best model with val_loss: {val_loss:.4f}')
    
    # Sauvegarder les règles symboliques si utilisées
    if use_symbolic_rules and symbolic_rules:
        rules_path = os.path.join(save_dir, 'symbolic_rules.json')
        symbolic_rules.save_rules(rules_path)
        print(f'Saved symbolic rules to {rules_path}')
    
    # Sauvegarder l'historique
    history_path = os.path.join(save_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f'Saved training history to {history_path}')
    
    return model, history
