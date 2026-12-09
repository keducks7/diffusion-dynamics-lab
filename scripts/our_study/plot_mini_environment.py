"""CPU-only figures from saved diagnostics; do not imply semantic correctness."""
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[2]
    folder = root / 'reports/mini_environment'
    stats = json.loads((folder / 'statistics.json').read_text())
    figures = folder / 'figures'; figures.mkdir(exist_ok=True)
    semantic = stats.get('cpu_current', {}).get('mask_semantics')
    if semantic:
        fig, ax = plt.subplots(figsize=(6.2, 4.2), layout='constrained')
        values = [semantic['native_blocked_position_attention'], semantic['explicit_additive_blocked_position_attention']]
        bars = ax.bar(['Native 0/1 additive bias', 'Explicit hard exclusion'], [100*v for v in values], color=['#CC6677', '#4477AA'])
        ax.bar_label(bars, fmt='%.2f%%', padding=4)
        ax.set(ylim=(0, 100), ylabel='Attention to a blocked position (%)', title='CPU synthetic mask-semantics check')
        fig.suptitle('Local semantics evidence; not full-model task performance', fontsize=10)
        for ext in ['png', 'pdf']: fig.savefig(figures / f'cpu_mask_semantics.{ext}', dpi=180)
        plt.close(fig)
    if stats['status'] != 'complete':
        print('GPU figures deferred: conditions incomplete or failed')
        return
    names = ['native_eager', 'official_auto', 'additive_mask_diagnostic']
    labels = ['Eager\nnative mask', 'Auto\nnative mask', 'Eager\nadditive diagnostic']
    colors = ['#CC6677', '#228833', '#4477AA']
    sets = ['simple_positive_control', 'historical_first4_per_task']
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), layout='constrained')
    for row, subset in enumerate(sets):
        groups = [stats['conditions'][n]['groups'][subset] for n in names]
        for col, (level, title) in enumerate([('word_level', 'Word adjacent repetition'), ('token_level', 'Token adjacent repetition')]):
            ax = axes[row, col]
            values = [g[level]['SRR']*100 if g[level] else 0 for g in groups]
            bars = ax.bar(labels, values, color=colors)
            ax.bar_label(bars, labels=[f"{v:.1f}%\nn={g['structurally_valid_n']}" if g[level] else 'N/A' for v, g in zip(values, groups)], padding=3, fontsize=8)
            ax.set(ylim=(0, 120), yticks=[0, 25, 50, 75, 100], ylabel='SRR (%)', title=title)
        ax = axes[row, 2]
        bars = ax.bar(labels, [g['length_mean'] for g in groups], color=colors)
        ax.bar_label(bars, fmt='%.1f', padding=3)
        ax.set(ylim=(0, 560), ylabel='Effective output tokens', title='Length (all 8 saved outputs)')
        axes[row, 0].set_ylabel(('Simple controls' if row == 0 else 'First historical prompts')+'\nSRR (%)')
    fig.suptitle('Mini runtime diagnostics: matched inputs, L512, Q-mode\nFixed diagnostic prompts; structural validity is not task correctness', fontsize=13)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'gpu_environment_diagnostics.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout='constrained')
    ymax_arr = max(stats['conditions'][n]['groups'][s]['word_level']['ARR_mean']*100 for n in names for s in sets)*1.3
    ymax_mrl = max(stats['conditions'][n]['groups'][s]['word_level']['MRL_max'] for n in names for s in sets)*1.2
    for row, subset in enumerate(sets):
        groups = [stats['conditions'][n]['groups'][subset]['word_level'] for n in names]
        for col, (key, scale, ymax, title) in enumerate([('ARR_mean', 100, ymax_arr, 'Word ARR (%)'), ('MRL_max', 1, ymax_mrl, 'Maximum word repetition run')]):
            ax = axes[row, col]
            bars = ax.bar(labels, [g[key]*scale for g in groups], color=colors)
            ax.bar_label(bars, fmt='%.2f' if col == 0 else '%.0f', padding=3)
            ax.set(ylim=(0, ymax), ylabel=title, title='Simple controls (8)' if row == 0 else 'First historical prompts (8)')
    fig.suptitle('Frequency and severity differ: compare ARR and maximum run separately\nFixed diagnostic controls; additive mask is an intervention', fontsize=12)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'gpu_repetition_severity.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
