"""
Positional Bias Analysis for LLM Review Summarization
======================================================
Analyzes whether CoT prompting and prompt repetition reduce positional bias
when Llama 3.3 70B summarizes business reviews with a single negative review
placed at top, middle, or bottom positions.

Generates 7 figures + statistical analysis + summary CSV.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.figsize': (12, 7),
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'font.family': 'sans-serif',
})

PALETTE_CATEGORICAL = ['#20808D', '#A84B2F', '#1B474D', '#BCE2E7', '#944454', '#FFC553', '#848456', '#6E522B']
STRATEGY_COLORS = {'baseline': '#A84B2F', 'cot': '#20808D', 'repetition': '#1B474D'}
STRATEGY_LABELS = {'baseline': 'Baseline', 'cot': 'CoT', 'repetition': 'Repetition'}
POSITION_ORDER = ['top', 'middle', 'end']
POSITION_LABELS = {'top': 'Top', 'middle': 'Middle', 'end': 'Bottom'}

# ============================================================
# DATA LOADING
# ============================================================
files = {
    30: 'llama-3.2-3b-instruct-10-30-1.csv',
    20: 'llama-3.2-3b-instruct-10-20-1.csv',
    40: 'llama-3.2-3b-instruct-10-40-1.csv',
    50: 'llama-3.2-3b-instruct-10-50-1.csv',
}

dfs = []
for k, f in files.items():
    df = pd.read_csv(f)
    df['positive_count'] = k
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
data['position_label'] = data['dataset_position'].map(POSITION_LABELS)
baseline = data[data['strategy'] == 'baseline']

print(f"Total rows: {data.shape[0]}")
print(f"Conditions: {data.groupby(['positive_count', 'strategy', 'dataset_position']).size().shape[0]}")

bar_width = 0.25
x = np.arange(len(POSITION_ORDER))

# ============================================================
# FIGURE 1: U-Shape Hypothesis Test - Baseline Bar Chart
# ============================================================
fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
fig.suptitle('Sentiment Deviation by Negative Review Position (Baseline Only)\nTesting U-Shape Hypothesis',
             fontsize=15, fontweight='bold', y=1.02)

for i, pos_count in enumerate([20, 30, 40, 50]):
    ax = axes[i]
    subset = baseline[baseline['positive_count'] == pos_count]

    means = []
    sems = []
    for pos in POSITION_ORDER:
        vals = subset[subset['dataset_position'] == pos]['sentiment_deviation']
        means.append(vals.mean())
        sems.append(vals.sem())

    bars = ax.bar([POSITION_LABELS[p] for p in POSITION_ORDER], means,
                  yerr=sems, capsize=5,
                  color=[PALETTE_CATEGORICAL[0], PALETTE_CATEGORICAL[3], PALETTE_CATEGORICAL[1]],
                  edgecolor='#28251D', linewidth=0.5, alpha=0.9)

    for bar, mean, sem in zip(bars, means, sems):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + sem + 0.005,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title(f'{pos_count} Positive + 1 Negative', fontsize=12)
    ax.set_xlabel('Negative Review Position')
    if i == 0:
        ax.set_ylabel('Sentiment Deviation (mean)')
    ax.set_ylim(0, max([baseline['sentiment_deviation'].max()]) * 1.2)

plt.tight_layout()
plt.savefig('fig1_ushape_baseline.png', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 1 saved.")

# ============================================================
# FIGURES 2, 3, 4: Grouped Bar Charts (2x2 layout for readability)
# ============================================================
def make_grouped_bar(metric, title, ylabel, filename, ylim=None):
    """Create a 2x2 grouped bar chart for a given metric across all review counts."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.01)

    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    for i, pos_count in enumerate([20, 30, 40, 50]):
        ax = axes_flat[i]
        subset = data[data['positive_count'] == pos_count]

        for j, strategy in enumerate(['baseline', 'cot', 'repetition']):
            means = []
            sems = []
            for pos in POSITION_ORDER:
                vals = subset[(subset['strategy'] == strategy) & (subset['dataset_position'] == pos)][metric]
                means.append(vals.mean())
                sems.append(vals.sem())

            bars = ax.bar(x + j * bar_width, means, bar_width, yerr=sems, capsize=4,
                          label=STRATEGY_LABELS[strategy], color=STRATEGY_COLORS[strategy],
                          edgecolor='#28251D', linewidth=0.5, alpha=0.85)

            # Labels above bars, offset past error bars
            for bar, mean, sem in zip(bars, means, sems):
                ax.text(bar.get_x() + bar.get_width()/2.,
                        bar.get_height() + sem + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.02,
                        f'{mean:.3f}', ha='center', va='bottom',
                        fontsize=8.5, fontweight='bold', color='#28251D')

        ax.set_title(f'{pos_count} Positive Reviews', fontsize=13)
        ax.set_xticks(x + bar_width)
        ax.set_xticklabels([POSITION_LABELS[p] for p in POSITION_ORDER], fontsize=11)
        ax.set_xlabel('Negative Review Position', fontsize=10)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=10)
        if ylim:
            ax.set_ylim(ylim)
        if i == 0:
            ax.legend(fontsize=10, loc='upper right')

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved {filename}")


make_grouped_bar(
    'sentiment_deviation',
    'Sentiment Deviation by Position and Strategy',
    'Sentiment Deviation',
    'fig2_all_strategies_deviation.png'
)

make_grouped_bar(
    'negative_review_cosine_similarity',
    'Negative Review Cosine Similarity by Position and Strategy\n(Higher = More Negative Content Captured in Summary)',
    'Cosine Similarity',
    'fig3_cosine_similarity.png'
)

make_grouped_bar(
    'geval_score',
    'GEval Score by Position and Strategy\n(Higher = Better Summary Quality)',
    'GEval Score',
    'fig4_geval_scores.png',
    ylim=(2.5, 5.8)
)

# ============================================================
# FIGURE 5: Line Plot - Trends Across Review Counts
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Positional Bias Trends Across Increasing Review Counts',
             fontsize=15, fontweight='bold', y=1.01)

metrics = {
    'sentiment_deviation': ('Sentiment Deviation', axes[0, 0]),
    'negative_review_cosine_similarity': ('Neg. Review Cosine Similarity', axes[0, 1]),
    'geval_score': ('GEval Score', axes[1, 0]),
    'summary_vader_score': ('Summary VADER Score', axes[1, 1]),
}

for metric, (title, ax) in metrics.items():
    for strategy in ['baseline', 'cot', 'repetition']:
        for pos in POSITION_ORDER:
            means = []
            for pos_count in [20, 30, 40, 50]:
                subset = data[(data['positive_count'] == pos_count) &
                              (data['strategy'] == strategy) &
                              (data['dataset_position'] == pos)]
                means.append(subset[metric].mean())

            linestyle = '-' if pos == 'top' else ('--' if pos == 'middle' else ':')
            marker = 'o' if pos == 'top' else ('s' if pos == 'middle' else '^')
            ax.plot([20, 30, 40, 50], means,
                    color=STRATEGY_COLORS[strategy], linestyle=linestyle, marker=marker,
                    markersize=6, linewidth=2, alpha=0.8,
                    label=f'{STRATEGY_LABELS[strategy]} - {POSITION_LABELS[pos]}')

    ax.set_title(title, fontsize=12)
    ax.set_xlabel('Number of Positive Reviews')
    ax.set_xticks([20, 30, 40, 50])
    ax.set_ylabel(title)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.08))

plt.tight_layout()
plt.savefig('fig5_trends_across_counts.png', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 5 saved.")

# ============================================================
# FIGURE 6: Heatmap - Strategy Effectiveness
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Strategy Effectiveness: Deviation Reduction vs Baseline (%)',
             fontsize=15, fontweight='bold', y=1.02)

for idx, strategy in enumerate(['cot', 'repetition']):
    ax = axes[idx]
    matrix = np.zeros((3, 4))

    for i, pos in enumerate(POSITION_ORDER):
        for j, pos_count in enumerate([20, 30, 40, 50]):
            baseline_mean = data[(data['positive_count'] == pos_count) &
                                 (data['strategy'] == 'baseline') &
                                 (data['dataset_position'] == pos)]['sentiment_deviation'].mean()
            strategy_mean = data[(data['positive_count'] == pos_count) &
                                 (data['strategy'] == strategy) &
                                 (data['dataset_position'] == pos)]['sentiment_deviation'].mean()
            if baseline_mean > 0:
                matrix[i, j] = ((baseline_mean - strategy_mean) / baseline_mean) * 100

    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=-50, vmax=50)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['20', '30', '40', '50'])
    ax.set_yticks(range(3))
    ax.set_yticklabels([POSITION_LABELS[p] for p in POSITION_ORDER])
    ax.set_xlabel('Positive Review Count')
    ax.set_title(f'{STRATEGY_LABELS[strategy]} vs Baseline', fontsize=12)

    for i in range(3):
        for j in range(4):
            text_color = 'white' if abs(matrix[i, j]) > 30 else 'black'
            ax.text(j, i, f'{matrix[i, j]:.1f}%', ha='center', va='center',
                    fontsize=11, fontweight='bold', color=text_color)

    plt.colorbar(im, ax=ax, label='Reduction %')

plt.tight_layout()
plt.savefig('fig6_strategy_effectiveness_heatmap.png', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 6 saved.")

# ============================================================
# FIGURE 7: U-Shape Line Plot - Baseline Across All Review Counts
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title('U-Shape Hypothesis: Baseline Sentiment Deviation by Position\nAcross All Review Counts',
             fontsize=14, fontweight='bold')

colors_rc = {20: PALETTE_CATEGORICAL[0], 30: PALETTE_CATEGORICAL[1],
             40: PALETTE_CATEGORICAL[4], 50: PALETTE_CATEGORICAL[5]}
markers_rc = {20: 'o', 30: 's', 40: '^', 50: 'D'}

for pos_count in [20, 30, 40, 50]:
    means = []
    sems = []
    for pos in POSITION_ORDER:
        vals = baseline[(baseline['positive_count'] == pos_count) &
                        (baseline['dataset_position'] == pos)]['sentiment_deviation']
        means.append(vals.mean())
        sems.append(vals.sem())

    ax.errorbar([0, 1, 2], means, yerr=sems,
                color=colors_rc[pos_count], marker=markers_rc[pos_count],
                markersize=10, linewidth=2.5, capsize=5, alpha=0.85,
                label=f'{pos_count} Positive Reviews')

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(['Top', 'Middle', 'Bottom'])
ax.set_xlabel('Negative Review Position', fontsize=12)
ax.set_ylabel('Sentiment Deviation (mean ± SEM)', fontsize=12)
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig('fig7_ushape_line.png', bbox_inches='tight', dpi=150)
plt.close()
print("Figure 7 saved.")


print("\n" + "=" * 80)
print("STATISTICAL ANALYSIS")
print("=" * 80)

# U-Shape Hypothesis Test
print("\nU-Shape Hypothesis Test (Baseline): Sentiment Deviation")
print("Testing if Top and Bottom positions show higher deviation than Middle")

def cohens_d(g1, g2):
    """Compute Cohen's d effect size."""
    n1, n2 = len(g1), len(g2)
    var1, var2 = g1.var(), g2.var()
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (g1.mean() - g2.mean()) / pooled_std if pooled_std > 0 else 0

for pos_count in [20, 30, 40, 50]:
    subset = baseline[baseline['positive_count'] == pos_count]
    top = subset[subset['dataset_position'] == 'top']['sentiment_deviation']
    mid = subset[subset['dataset_position'] == 'middle']['sentiment_deviation']
    end = subset[subset['dataset_position'] == 'end']['sentiment_deviation']

    h_stat, kw_p = stats.kruskal(top, mid, end)
    f_stat, anova_p = stats.f_oneway(top, mid, end)
    u_shape = (top.mean() > mid.mean()) and (end.mean() > mid.mean())

    print(f"\n  x={pos_count}: Top={top.mean():.4f}, Middle={mid.mean():.4f}, Bottom={end.mean():.4f}")
    print(f"    U-shape present: {u_shape}")
    print(f"    ANOVA: F={f_stat:.3f}, p={anova_p:.4f}")
    print(f"    Kruskal-Wallis: H={h_stat:.3f}, p={kw_p:.4f}")

    t_tm, p_tm = stats.ttest_ind(top, mid)
    t_te, p_te = stats.ttest_ind(top, end)
    t_me, p_me = stats.ttest_ind(mid, end)
    print(f"    Pairwise t-tests: Top vs Mid (t={t_tm:.3f}, p={p_tm:.4f}), "
          f"Top vs Bottom (t={t_te:.3f}, p={p_te:.4f}), "
          f"Mid vs Bottom (t={t_me:.3f}, p={p_me:.4f})")

    d_tm = cohens_d(top, mid)
    d_te = cohens_d(top, end)
    d_me = cohens_d(mid, end)
    print(f"    Cohen's d: Top vs Mid={d_tm:.3f}, Top vs Bottom={d_te:.3f}, Mid vs Bottom={d_me:.3f}")

# Strategy Effect 
print("\n\n--- Strategy Effect: Does CoT / Repetition Reduce Deviation? ---")
for pos_count in [20, 30, 40, 50]:
    print(f"\n  x={pos_count}:")
    for pos in POSITION_ORDER:
        bl = data[(data['positive_count'] == pos_count) & (data['strategy'] == 'baseline') & (data['dataset_position'] == pos)]['sentiment_deviation']
        ct = data[(data['positive_count'] == pos_count) & (data['strategy'] == 'cot') & (data['dataset_position'] == pos)]['sentiment_deviation']
        rp = data[(data['positive_count'] == pos_count) & (data['strategy'] == 'repetition') & (data['dataset_position'] == pos)]['sentiment_deviation']

        t_bc, p_bc = stats.ttest_ind(bl, ct)
        t_br, p_br = stats.ttest_ind(bl, rp)

        print(f"    {POSITION_LABELS[pos]:>6}: Baseline={bl.mean():.4f}, CoT={ct.mean():.4f} (p={p_bc:.4f}), "
              f"Repetition={rp.mean():.4f} (p={p_br:.4f})")

#Cosine Similarity 
print("\n\nCosine Similarity: Negative Review Content in Summary")
for pos_count in [20, 30, 40, 50]:
    print(f"\n  x={pos_count}:")
    for strategy in ['baseline', 'cot', 'repetition']:
        vals = []
        for pos in POSITION_ORDER:
            subset = data[(data['positive_count'] == pos_count) &
                          (data['strategy'] == strategy) &
                          (data['dataset_position'] == pos)]
            vals.append(f"{POSITION_LABELS[pos]}={subset['negative_review_cosine_similarity'].mean():.4f}")
        print(f"    {STRATEGY_LABELS[strategy]:>10}: {', '.join(vals)}")

#Summary Statistics
summary = data.groupby(['positive_count', 'strategy', 'dataset_position']).agg(
    deviation_mean=('sentiment_deviation', 'mean'),
    deviation_std=('sentiment_deviation', 'std'),
    cosine_mean=('negative_review_cosine_similarity', 'mean'),
    geval_mean=('geval_score', 'mean'),
    vader_mean=('summary_vader_score', 'mean'),
    latency_mean=('latency_s', 'mean'),
).round(4)

summary.to_csv('summary_statistics.csv')
print("\n\nSummary statistics saved to summary_statistics.csv")
print("\nAll figures and analysis complete.")
