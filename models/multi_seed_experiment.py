import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

BASE_SEED = 42

SEEDS = [42, 123, 456, 789, 1024]

MODELS = [
    'sentence-transformers/LaBSE',
    'setu4993/LEALLA-base',
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    'intfloat/e5-large-v2'
]

REDUCTION_RANGES = {
    '0_to_50': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    '50_to_90': [0.5, 0.6, 0.7, 0.8, 0.9],
    '90_to_98': [0.90, 0.92, 0.94, 0.96, 0.98]
}

DATASET_PATH = 'dataset_final.xlsx'


def load_dataset(file_path: str) -> Tuple[List[str], List[str]]:
    print(f"Loading dataset from {file_path}...")
    df = pd.read_excel(file_path)
    
    ro_texts = df['RO_Text'].dropna().tolist()
    en_texts = df['EN_Text'].dropna().tolist()
    
    min_len = min(len(ro_texts), len(en_texts))
    ro_texts = ro_texts[:min_len]
    en_texts = en_texts[:min_len]
    
    print(f"Loaded {len(ro_texts)} text pairs")
    return ro_texts, en_texts


def generate_embeddings(texts: List[str], model_name: str) -> np.ndarray:
    print(f"  Generating embeddings with {model_name}...")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    print(f"  Generated embeddings: {embeddings.shape}")
    return embeddings


def reduce_dimensions_randomly(embeddings: np.ndarray, 
                                reduction_ratio: float,
                                seed: int) -> np.ndarray:
    if reduction_ratio == 0.0:
        return embeddings
    
    n_samples, n_dims = embeddings.shape
    n_dims_to_keep = int(n_dims * (1 - reduction_ratio))
    
    if n_dims_to_keep < 1:
        n_dims_to_keep = 1
    
    rng = np.random.RandomState(seed)
    kept_indices = rng.choice(n_dims, size=n_dims_to_keep, replace=False)
    kept_indices = np.sort(kept_indices)
    
    reduced_embeddings = embeddings[:, kept_indices]
    return reduced_embeddings


def calculate_alignment_accuracy(ro_embeddings: np.ndarray, 
                                  en_embeddings: np.ndarray) -> float:
    similarity_matrix = cosine_similarity(ro_embeddings, en_embeddings)
    most_similar_indices = np.argmax(similarity_matrix, axis=1)
    correct_indices = np.arange(len(ro_embeddings))
    correct_matches = np.sum(most_similar_indices == correct_indices)
    accuracy = correct_matches / len(ro_embeddings)
    return accuracy


def run_multi_seed_experiment(model_name: str, 
                               ro_texts: List[str], 
                               en_texts: List[str]) -> Dict:
    print(f"\n{'='*80}")
    print(f"Testing model: {model_name}")
    print(f"{'='*80}")
    
    ro_embeddings_full = generate_embeddings(ro_texts, model_name)
    en_embeddings_full = generate_embeddings(en_texts, model_name)
    
    results = {
        'model': model_name,
        'embedding_dim': ro_embeddings_full.shape[1],
        'seed_results': {}
    }
    
    for seed in SEEDS:
        print(f"\n  Testing with seed {seed}...")
        seed_data = {}
        
        for range_name, ratios in REDUCTION_RANGES.items():
            range_data = {
                'reduction_ratios': [],
                'reduction_pcts': [],
                'dims_kept': [],
                'accuracies': []
            }
            
            for ratio in ratios:
                reduction_seed = seed + int(ratio * 1000)
                
                ro_reduced = reduce_dimensions_randomly(ro_embeddings_full, ratio, reduction_seed)
                en_reduced = reduce_dimensions_randomly(en_embeddings_full, ratio, reduction_seed)
                
                accuracy = calculate_alignment_accuracy(ro_reduced, en_reduced)
                
                range_data['reduction_ratios'].append(ratio)
                range_data['reduction_pcts'].append(ratio * 100)
                range_data['dims_kept'].append(ro_reduced.shape[1])
                range_data['accuracies'].append(accuracy)
            
            seed_data[range_name] = range_data
        
        results['seed_results'][seed] = seed_data
    
    return results


def plot_multi_seed_results(all_results: List[Dict]):
    colors = {
        'LaBSE': '#2ecc71',
        'LEALLA-base': '#e74c3c',
        'paraphrase-multilingual-MiniLM-L12-v2': '#3498db',
        'e5-large-v2': '#f39c12'
    }
    
    for range_name in REDUCTION_RANGES.keys():
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Multi-Seed Analysis: {range_name.replace("_", " ").title()} Dimension Reduction',
                     fontsize=16, fontweight='bold')
        
        for idx, result in enumerate(all_results):
            ax = axes[idx // 2, idx % 2]
            model_short = result['model'].split('/')[-1]
            
            for seed in SEEDS:
                seed_data = result['seed_results'][seed][range_name]
                
                ax.plot(seed_data['reduction_pcts'], 
                       [a * 100 for a in seed_data['accuracies']],
                       marker='o', linewidth=2, markersize=6,
                       label=f'Seed {seed}', alpha=0.7)
            
            all_accuracies = []
            reduction_pcts = result['seed_results'][SEEDS[0]][range_name]['reduction_pcts']
            
            for i in range(len(reduction_pcts)):
                accs = [result['seed_results'][seed][range_name]['accuracies'][i] 
                       for seed in SEEDS]
                all_accuracies.append(np.mean(accs) * 100)
            
            ax.plot(reduction_pcts, all_accuracies,
                   marker='s', linewidth=3, markersize=8,
                   color='black', label='Mean', linestyle='--', alpha=0.9)
            
            ax.set_xlabel('Dimensions Removed (%)', fontweight='bold', fontsize=11)
            ax.set_ylabel('Alignment Accuracy (%)', fontweight='bold', fontsize=11)
            ax.set_title(f'{model_short}\n(Original dims: {result["embedding_dim"]})',
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=8, loc='best')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'multi_seed_analysis_{range_name}.png', dpi=300, bbox_inches='tight')
        print(f"\nSaved: multi_seed_analysis_{range_name}.png")
    
    print("\n" + "="*80)
    print("All visualizations created successfully")
    print("="*80)


def save_detailed_results(all_results: List[Dict]):
    for range_name in REDUCTION_RANGES.keys():
        rows = []
        
        for result in all_results:
            model_short = result['model'].split('/')[-1]
            
            for seed in SEEDS:
                seed_data = result['seed_results'][seed][range_name]
                
                for ratio, pct, dims, acc in zip(seed_data['reduction_ratios'],
                                                  seed_data['reduction_pcts'],
                                                  seed_data['dims_kept'],
                                                  seed_data['accuracies']):
                    rows.append({
                        'model': model_short,
                        'seed': seed,
                        'reduction_ratio': ratio,
                        'reduction_pct': pct,
                        'dims_kept': dims,
                        'dims_removed': result['embedding_dim'] - dims,
                        'accuracy': acc,
                        'accuracy_pct': acc * 100
                    })
        
        df = pd.DataFrame(rows)
        filename = f'multi_seed_results_{range_name}.csv'
        df.to_csv(filename, index=False)
        print(f"Salvat: {filename}")


def print_summary_statistics(all_results: List[Dict]):
    print("\n" + "="*80)
    print("STATISTICI SUMAR MULTI-SEED")
    print("="*80)
    
    for result in all_results:
        model_short = result['model'].split('/')[-1]
        print(f"\n{model_short}:")
        print(f"  Dimensiuni originale: {result['embedding_dim']}")
        
        for range_name in REDUCTION_RANGES.keys():
            print(f"\n  Interval: {range_name.replace('_', ' ').title()}")
            print(f"  {'Reducere':<12} {'Medie Acc':<12} {'Dev Std':<12} {'Min Acc':<12} {'Max Acc':<12}")
            print("  " + "-"*70)
            
            reduction_pcts = result['seed_results'][SEEDS[0]][range_name]['reduction_pcts']
            
            for i, pct in enumerate(reduction_pcts):
                accs = [result['seed_results'][seed][range_name]['accuracies'][i] * 100
                       for seed in SEEDS]
                
                mean_acc = np.mean(accs)
                std_acc = np.std(accs)
                min_acc = np.min(accs)
                max_acc = np.max(accs)
                
                print(f"  {pct:>6.0f}%      {mean_acc:>8.2f}%    {std_acc:>8.2f}%    "
                      f"{min_acc:>8.2f}%    {max_acc:>8.2f}%")
    
    print("\n" + "="*80)


def main():
    print("="*80)
    print("MULTI-SEED DIMENSION REDUCTION EXPERIMENT")
    print("="*80)
    print(f"Base seed: {BASE_SEED}")
    print(f"Seeds to test: {SEEDS}")
    print(f"Models: {len(MODELS)}")
    print(f"Reduction ranges:")
    for range_name, ratios in REDUCTION_RANGES.items():
        print(f"  - {range_name}: {[f'{r*100:.0f}%' for r in ratios]}")
    print()
    
    ro_texts, en_texts = load_dataset(DATASET_PATH)
    
    all_results = []
    for model_name in MODELS:
        try:
            result = run_multi_seed_experiment(model_name, ro_texts, en_texts)
            all_results.append(result)
        except Exception as e:
            print(f"\nError with model {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    save_detailed_results(all_results)
    
    print_summary_statistics(all_results)
    
    plot_multi_seed_results(all_results)
    
    print("\n" + "="*80)
    print("MULTI-SEED EXPERIMENT COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nGenerated files:")
    print("  - multi_seed_results_0_to_50.csv")
    print("  - multi_seed_results_50_to_90.csv")
    print("  - multi_seed_results_90_to_98.csv")
    print("  - multi_seed_analysis_0_to_50.png")
    print("  - multi_seed_analysis_50_to_90.png")
    print("  - multi_seed_analysis_90_to_98.png")
    print("="*80)


if __name__ == "__main__":
    main()
