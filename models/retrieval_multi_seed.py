import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# SETUP EXPERIMENT PARAMETERS
CUT_LEVELS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEEDS = [42, 43, 44, 45, 46]

# Load Data
df = pd.read_excel("dataset_final.xlsx")

# Clean Data (Safety Check)
df = df.dropna(subset=['RO_Text', 'EN_Text'])
df['RO_Text'] = df['RO_Text'].astype(str)
df['EN_Text'] = df['EN_Text'].astype(str)

# GPU Check
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Loaded {len(df)} pairs. Running on: {device.upper()}")
print("-" * 95)

# THE MODELS
models_to_test = [
    # 1. LaBSE
    {'name': 'sentence-transformers/LaBSE', 'label': 'LaBSE (Standard)', 'prefix': ''},

    # 2. LEALLA
    {'name': 'setu4993/LEALLA-large', 'label': 'LEALLA (Distilled)', 'prefix': ''},

    # 3. MiniLM
    {'name': 'paraphrase-multilingual-MiniLM-L12-v2', 'label': 'Multi-MiniLM (Fixed)', 'prefix': ''},

    # 4. E5-Large
    {'name': 'intfloat/multilingual-e5-large', 'label': 'E5-Large (Modern)', 'prefix': 'query: '}
]


def calculate_accuracy(source_vecs, target_vecs):
    sim_matrix = cosine_similarity(source_vecs, target_vecs) # how close two vectors are (1 perfect match, -1 opposite)
    predictions = np.argmax(sim_matrix, axis=1) # for each romanian sentence finds index of most similar english sentence
    correct = np.sum(predictions == np.arange(len(source_vecs)))
    return (correct / len(source_vecs)) * 100


# THE LOOP
all_results = []

print(f"{'MODEL':<20} | {'CUT %':<6} | {'KEEP DIMS':<9} | {'AVG ACCURACY':<12} | {'DROP':<6}")
print("-" * 75)

for m in models_to_test:
    try:
        # Load Model
        trust = m.get('trust', False)
        model = SentenceTransformer(m['name'], trust_remote_code=trust, device=device)

        # Encode Full Vectors
        prefix = m['prefix']
        ro_full = model.encode([prefix + t for t in df['RO_Text']], show_progress_bar=False)
        en_full = model.encode([prefix + t for t in df['EN_Text']], show_progress_bar=False)

        full_dims = ro_full.shape[1] # the number of dimensions

        for cut_frac in CUT_LEVELS:

            # For normal (baseline)
            if cut_frac == 0.0:
                avg_acc = calculate_accuracy(ro_full, en_full)
                dims_to_keep_count = full_dims
                drop = 0.0
            else:
                acc_scores = []
                dims_to_keep_count = int(full_dims * (1 - cut_frac))

                # Prevent crashing if dimensions get too small (< 2)
                if dims_to_keep_count < 2:
                    dims_to_keep_count = 2

                for seed in SEEDS:
                    np.random.seed(seed)

                    # Pick random indices to keep
                    keep_idx = np.random.choice(full_dims, size=dims_to_keep_count, replace=False)

                    ro_cut = ro_full[:, keep_idx] # only keep those
                    en_cut = en_full[:, keep_idx]

                    score = calculate_accuracy(ro_cut, en_cut)
                    acc_scores.append(score)

                # Average the 5 runs
                avg_acc = np.mean(acc_scores)

                # Calculate Drop
                baseline_acc = next(item['Accuracy'] for item in all_results
                                    if item['Model'] == m['label'] and item['Cut_Percentage'] == 0)
                drop = baseline_acc - avg_acc

            # Print row
            print(
                f"{m['label']:<20} | {int(cut_frac * 100)}%    | {dims_to_keep_count:<9} | {avg_acc:.1f}%       | -{drop:.1f}%")

            # Save Data for Graphing
            all_results.append({
                'Model': m['label'],
                'Cut_Percentage': int(cut_frac * 100),
                'Kept_Dimensions': dims_to_keep_count,
                'Accuracy': avg_acc
            })

        print("-" * 75)

    except Exception as e:
        print(f"Error with {m['label']}: {e}")

# Generate Graphs
if len(all_results) > 0:
    print("\nGenerating Degradation Curve...")
    df_res = pd.DataFrame(all_results)

    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid")


    sns.lineplot(data=df_res, x='Cut_Percentage', y='Accuracy', hue='Model',
                 marker='o', markersize=8, linewidth=3, palette='viridis')

    plt.title('The Breaking Point: Retrieval Accuracy vs. Dimensions Removed', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.xlabel('Percentage of Dimensions Removed', fontsize=12)

    plt.xticks([0, 50, 60, 70, 80, 90, 95],
               ['0%\n(Baseline)', '50%', '60%', '70%', '80%', '90%', '95%\n(Extreme)'])

    plt.ylim(0, 110)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title='Model Architecture', title_fontsize='12', loc='lower left')

    plt.tight_layout()
    plt.savefig('graph_degradation_curve_full.png', dpi=300)
    plt.show()
    print("Saved 'graph_degradation_curve_full.png'")
else:
    print("No results generated.")
