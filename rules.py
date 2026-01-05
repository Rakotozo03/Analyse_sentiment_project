import torch
import torch.nn as nn
import json
import numpy as np

class SymbolicRules:
    """
    Implémentation des règles symboliques pour contraindre le modèle neuronal
    """
    def __init__(self, emotion_columns, lambda_param=0.1):
        """
        Initialise les règles symboliques
        
        Args:
            emotion_columns (list): Liste des noms des émotions
            lambda_param (float): Poids de la pénalité symbolique dans la loss
        """
        self.emotion_columns = emotion_columns
        self.emotion_to_idx = {emotion: idx for idx, emotion in enumerate(emotion_columns)}
        self.lambda_param = lambda_param
        
        # Définir les règles
        self.rules = self._define_rules()
        
    def _define_rules(self):
        """
        Définit les règles symboliques
        
        Returns:
            list: Liste de règles
        """
        rules = []
        
        # Règle 1: Si joy → not anger
        rules.append({
            'name': 'joy_not_anger',
            'type': 'mutual_exclusion',
            'emotions': ['joy', 'anger'],
            'description': 'Joy and anger are mutually exclusive'
        })
        
        # Règle 2: Si sadness → not amusement
        rules.append({
            'name': 'sadness_not_amusement',
            'type': 'mutual_exclusion',
            'emotions': ['sadness', 'amusement'],
            'description': 'Sadness and amusement are mutually exclusive'
        })
        
        # Règle 3: admiration, gratitude, pride forment un cluster positif cohérent
        rules.append({
            'name': 'positive_cluster',
            'type': 'co_occurrence',
            'emotions': ['admiration', 'gratitude', 'pride'],
            'description': 'Admiration, gratitude, and pride form a coherent positive cluster'
        })
        
        # Règles additionnelles pour enrichir le modèle
        # Règle 4: Si fear → not joy
        rules.append({
            'name': 'fear_not_joy',
            'type': 'mutual_exclusion',
            'emotions': ['fear', 'joy'],
            'description': 'Fear and joy are mutually exclusive'
        })
        
        # Règle 5: Si disgust → not love
        rules.append({
            'name': 'disgust_not_love',
            'type': 'mutual_exclusion',
            'emotions': ['disgust', 'love'],
            'description': 'Disgust and love are mutually exclusive'
        })
        
        # Règle 6: Si neutral → aucune autre émotion
        rules.append({
            'name': 'neutral_exclusivity',
            'type': 'neutral_exclusivity',
            'emotions': ['neutral'],
            'description': 'Neutral is mutually exclusive with all other emotions'
        })
        
        return rules
    
    def compute_symbolic_penalty(self, logits, labels=None):
        """
        Calcule la pénalité symbolique basée sur les violations des règles
        
        Args:
            logits (torch.Tensor): Logits du modèle (batch_size, num_labels)
            labels (torch.Tensor, optional): Étiquettes réelles
            
        Returns:
            torch.Tensor: Pénalité symbolique
        """
        # Convertir les logits en probabilités avec sigmoid
        probs = torch.sigmoid(logits)
        batch_size = probs.shape[0]
        total_penalty = torch.tensor(0.0, device=logits.device)
        
        for rule in self.rules:
            if rule['type'] == 'mutual_exclusion':
                # Règles d'exclusion mutuelle
                idx1 = self.emotion_to_idx[rule['emotions'][0]]
                idx2 = self.emotion_to_idx[rule['emotions'][1]]
                
                # Pénalité si les deux probabilités sont élevées
                penalty = torch.mean(probs[:, idx1] * probs[:, idx2])
                total_penalty += penalty
                
            elif rule['type'] == 'co_occurrence':
                # Règles de co-occurrence
                indices = [self.emotion_to_idx[emotion] for emotion in rule['emotions']]
                
                # Calculer la variance entre les probabilités des émotions du cluster
                cluster_probs = probs[:, indices]
                mean_prob = torch.mean(cluster_probs, dim=1, keepdim=True)
                variance = torch.mean((cluster_probs - mean_prob) ** 2)
                
                # Pénaliser si la variance est élevée (incohérence dans le cluster)
                total_penalty += variance
                
            elif rule['type'] == 'neutral_exclusivity':
                # Règle d'exclusivité pour neutre
                neutral_idx = self.emotion_to_idx['neutral']
                other_indices = [i for i, emotion in enumerate(self.emotion_columns) if emotion != 'neutral']
                
                # Pénalité si neutre est présent avec d'autres émotions
                neutral_probs = probs[:, neutral_idx].unsqueeze(1)  # (batch_size, 1)
                other_probs = probs[:, other_indices]  # (batch_size, num_other_emotions)
                
                # Calculer la probabilité conjointe
                joint_probs = neutral_probs * other_probs
                penalty = torch.mean(torch.sum(joint_probs, dim=1))
                total_penalty += penalty
        
        return total_penalty
    
    def compute_rule_violation_rate(self, probs, threshold=0.5):
        """
        Calcule le taux de violation des règles sur un ensemble de prédictions
        
        Args:
            probs (torch.Tensor): Probabilités prédites (batch_size, num_labels)
            threshold (float): Seuil pour binariser les prédictions
            
        Returns:
            dict: Taux de violation pour chaque règle et taux global
        """
        # Binariser les prédictions
        binary_preds = (probs > threshold).float()
        batch_size = binary_preds.shape[0]
        
        violation_rates = {}
        total_violations = 0
        total_possible_violations = 0
        
        for rule in self.rules:
            violations = 0
            
            if rule['type'] == 'mutual_exclusion':
                idx1 = self.emotion_to_idx[rule['emotions'][0]]
                idx2 = self.emotion_to_idx[rule['emotions'][1]]
                
                # Compter les cas où les deux émotions sont prédites
                violations = torch.sum(binary_preds[:, idx1] * binary_preds[:, idx2]).item()
                total_possible_violations += batch_size
                
            elif rule['type'] == 'co_occurrence':
                indices = [self.emotion_to_idx[emotion] for emotion in rule['emotions']]
                
                # Compter les cas où une seule émotion du cluster est prédite
                cluster_preds = binary_preds[:, indices]
                sum_preds = torch.sum(cluster_preds, dim=1)
                
                # Violation si exactement une émotion est prédite
                violations = torch.sum(sum_preds == 1).item()
                total_possible_violations += batch_size
                
            elif rule['type'] == 'neutral_exclusivity':
                neutral_idx = self.emotion_to_idx['neutral']
                other_indices = [i for i, emotion in enumerate(self.emotion_columns) if emotion != 'neutral']
                
                # Compter les cas où neutre est prédit avec au moins une autre émotion
                neutral_preds = binary_preds[:, neutral_idx]
                other_preds = binary_preds[:, other_indices]
                
                # Violation si neutre est prédit et au moins une autre émotion est prédite
                violations = torch.sum(neutral_preds * (torch.sum(other_preds, dim=1) > 0)).item()
                total_possible_violations += batch_size
            
            violation_rates[rule['name']] = violations / batch_size if batch_size > 0 else 0
            total_violations += violations
        
        # Taux global de violation
        global_violation_rate = total_violations / total_possible_violations if total_possible_violations > 0 else 0
        violation_rates['global'] = global_violation_rate
        
        return violation_rates
    
    def save_rules(self, file_path):
        """
        Sauvegarde les règles dans un fichier JSON
        
        Args:
            file_path (str): Chemin du fichier de sortie
        """
        rules_data = {
            'emotion_columns': self.emotion_columns,
            'lambda_param': self.lambda_param,
            'rules': self.rules
        }
        
        with open(file_path, 'w') as f:
            json.dump(rules_data, f, indent=2)
    
    @classmethod
    def load_rules(cls, file_path):
        """
        Charge les règles depuis un fichier JSON
        
        Args:
            file_path (str): Chemin du fichier
            
        Returns:
            SymbolicRules: Instance de SymbolicRules
        """
        with open(file_path, 'r') as f:
            rules_data = json.load(f)
        
        instance = cls(rules_data['emotion_columns'], rules_data['lambda_param'])
        instance.rules = rules_data['rules']
        
        return instance
