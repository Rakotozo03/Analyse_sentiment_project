import argparse
import os
import torch

from data import load_goemotions_data, create_data_loaders
from model import DistilBertForMultiLabelClassification
from train import train_model
from evaluate import load_model, compare_models

def main(args):
    """
    Fonction principale pour orchestrer l'entraînement et l'évaluation
    """
    # Définir l'appareil
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Créer les répertoires nécessaires
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Charger les données
    print("Loading data...")
    train_dataset, val_dataset, test_dataset, emotion_columns = load_goemotions_data(
        args.data_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state
    )
    
    print(f"Emotion columns: {emotion_columns}")
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Créer les DataLoaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=args.batch_size
    )
    
    # Entraîner le modèle de base (sans règles symboliques)
    print("\nTraining baseline model...")
    baseline_model, baseline_history = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        emotion_columns=emotion_columns,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lambda_param=args.lambda_param,
        device=device,
        save_dir=os.path.join(args.save_dir, 'baseline'),
        use_symbolic_rules=False
    )
    
    # Entraîner le modèle neuro-symbolique
    print("\nTraining neuro-symbolic model...")
    neuro_symbolic_model, neuro_symbolic_history = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        emotion_columns=emotion_columns,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lambda_param=args.lambda_param,
        device=device,
        save_dir=os.path.join(args.save_dir, 'neuro_symbolic'),
        use_symbolic_rules=True
    )
    
    # Charger les meilleurs modèles
    print("\nLoading best models for evaluation...")
    baseline_model = load_model(
        os.path.join(args.save_dir, 'baseline', 'best_model.pth'),
        num_labels=len(emotion_columns),
        device=device
    )
    
    neuro_symbolic_model = load_model(
        os.path.join(args.save_dir, 'neuro_symbolic', 'best_model.pth'),
        num_labels=len(emotion_columns),
        device=device
    )
    
    # Comparer les modèles
    print("\nComparing models...")
    results = compare_models(
        baseline_model=baseline_model,
        neuro_symbolic_model=neuro_symbolic_model,
        test_loader=test_loader,
        emotion_columns=emotion_columns,
        device=device,
        save_dir=args.save_dir
    )
    
    # Afficher un résumé des résultats
    print("\nResults Summary:")
    print(f"Baseline - Exact Match Ratio: {results['baseline']['exact_match_ratio']:.4f}")
    print(f"Baseline - Hamming Loss: {results['baseline']['hamming_loss']:.4f}")
    print(f"Baseline - F1 Macro: {results['baseline']['f1_macro']:.4f}")
    print(f"Baseline - Global Violation Rate: {results['baseline']['violation_rate_global']:.4f}")
    
    print(f"\nNeuro-Symbolic - Exact Match Ratio: {results['neuro_symbolic']['exact_match_ratio']:.4f}")
    print(f"Neuro-Symbolic - Hamming Loss: {results['neuro_symbolic']['hamming_loss']:.4f}")
    print(f"Neuro-Symbolic - F1 Macro: {results['neuro_symbolic']['f1_macro']:.4f}")
    print(f"Neuro-Symbolic - Global Violation Rate: {results['neuro_symbolic']['violation_rate_global']:.4f}")
    
    print("\nDifferences (Neuro-Symbolic - Baseline):")
    print(f"Exact Match Ratio: {results['comparison']['exact_match_ratio']['difference']:.4f}")
    print(f"Hamming Loss: {results['comparison']['hamming_loss']['difference']:.4f}")
    print(f"F1 Macro: {results['comparison']['f1_macro']['difference']:.4f}")
    print(f"Global Violation Rate: {results['comparison']['violation_rate_global']['difference']:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuro-Symbolic Emotion Classification")
    
    # Arguments pour les données
    parser.add_argument('--data_path', type=str, required=True, 
                        help='Path to the GoEmotions CSV file')
    
    # Arguments pour l'entraînement
    parser.add_argument('--num_epochs', type=int, default=5, 
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, 
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=2e-5, 
                        help='Learning rate')
    parser.add_argument('--lambda_param', type=float, default=0.1, 
                        help='Weight for symbolic penalty in loss')
    
    # Arguments pour la division des données
    parser.add_argument('--test_size', type=float, default=0.2, 
                        help='Proportion of data for testing')
    parser.add_argument('--val_size', type=float, default=0.1, 
                        help='Proportion of data for validation')
    parser.add_argument('--random_state', type=int, default=42, 
                        help='Random seed for reproducibility')
    
    # Arguments pour la sauvegarde
    parser.add_argument('--save_dir', type=str, default='./results', 
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    main(args)
