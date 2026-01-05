import torch
import numpy as np
from sklearn.metrics import hamming_loss, f1_score, accuracy_score
import json
import os
from tqdm import tqdm

from model import DistilBertForMultiLabelClassification
from rules import SymbolicRules

def evaluate_model(model, test_loader, emotion_columns, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Évalue le modèle sur l'ensemble de test
    
    Args:
        model: Modèle entraîné
        test_loader: DataLoader pour le test
        emotion_columns (list): Liste des noms des émotions
        device (str): Appareil d'exécution
        
    Returns:
        dict: Métriques d'évaluation
    """
    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            
            # Convertir en probabilités
            probs = torch.sigmoid(logits)
            
            # Binariser les prédictions avec un seuil de 0.5
            preds = (probs > 0.5).float()
            
            # Stocker les résultats
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
    
    # Concaténer tous les batches
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)
    all_preds = np.vstack(all_preds)
    
    # Calculer les métriques
    metrics = {}
    
    # Exact Match Ratio (Subset Accuracy)
    metrics['exact_match_ratio'] = accuracy_score(all_labels, all_preds)
    
    # Hamming Loss
    metrics['hamming_loss'] = hamming_loss(all_labels, all_preds)
    
    # F1 Score (macro)
    metrics['f1_macro'] = f1_score(all_labels, all_preds, average='macro')
    
    # F1 Score (micro)
    metrics['f1_micro'] = f1_score(all_labels, all_preds, average='micro')
    
    # F1 Score par émotion
    f1_scores = f1_score(all_labels, all_preds, average=None)
    for i, emotion in enumerate(emotion_columns):
        metrics[f'f1_{emotion}'] = f1_scores[i]
    
    # Calculer le taux de violation des règles
    symbolic_rules = SymbolicRules(emotion_columns)
    violation_rates = symbolic_rules.compute_rule_violation_rate(torch.FloatTensor(all_probs))
    
    for rule_name, rate in violation_rates.items():
        metrics[f'violation_rate_{rule_name}'] = rate
    
    return metrics, all_probs

def compare_models(
    baseline_model, 
    neuro_symbolic_model, 
    test_loader, 
    emotion_columns, 
    device='cuda' if torch.cuda.is_available() else 'cpu',
    save_dir='./results'
):
    """
    Compare le modèle de base avec le modèle neuro-symbolique
    
    Args:
        baseline_model: Modèle de base (sans règles)
        neuro_symbolic_model: Modèle neuro-symbolique
        test_loader: DataLoader pour le test
        emotion_columns (list): Liste des noms des émotions
        device (str): Appareil d'exécution
        save_dir (str): Répertoire de sauvegarde
        
    Returns:
        dict: Métriques pour les deux modèles
    """
    # Créer le répertoire de sauvegarde s'il n'existe pas
    os.makedirs(save_dir, exist_ok=True)
    
    print("Evaluating baseline model...")
    baseline_metrics, baseline_probs = evaluate_model(baseline_model, test_loader, emotion_columns, device)
    
    print("Evaluating neuro-symbolic model...")
    neuro_symbolic_metrics, neuro_symbolic_probs = evaluate_model(neuro_symbolic_model, test_loader, emotion_columns, device)
    
    # Calculer les différences
    comparison = {}
    for key in baseline_metrics:
        if key in neuro_symbolic_metrics:
            comparison[key] = {
                'baseline': baseline_metrics[key],
                'neuro_symbolic': neuro_symbolic_metrics[key],
                'difference': neuro_symbolic_metrics[key] - baseline_metrics[key]
            }
    
    # Sauvegarder les résultats
    results_path = os.path.join(save_dir, 'metrics.json')
    with open(results_path, 'w') as f:
        json.dump({
            'baseline': baseline_metrics,
            'neuro_symbolic': neuro_symbolic_metrics,
            'comparison': comparison
        }, f, indent=2)
    
    print(f"Saved results to {results_path}")
    
    return {
        'baseline': baseline_metrics,
        'neuro_symbolic': neuro_symbolic_metrics,
        'comparison': comparison
    }

def load_model(model_path, num_labels, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Charge un modèle entraîné
    
    Args:
        model_path (str): Chemin vers le fichier du modèle
        num_labels (int): Nombre de labels
        device (str): Appareil d'exécution
        
    Returns:
        model: Modèle chargé
    """
    # Initialiser le modèle
    model = DistilBertForMultiLabelClassification(num_labels=num_labels)
    model = model.to(device)
    
    # Charger les poids
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model
