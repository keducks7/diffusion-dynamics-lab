"""Plot complete saved Mini2.0 large-study statistics, without timing metrics."""
import json
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[2]
    out = root / 'reports/a800_mini20_expanded_gpu3'
    stats = json.loads((out / 'statistics.json').read_text())
    if stats['status'] != 'complete':
        print('Figures deferred: fixed observations and validations incomplete')
        return
    groups = [('writingprompts500', 'story'), ('multitask400', 'qa'), ('multitask400', 'math'),
              ('multitask400', 'code'), ('multitask400', 'summary')]
    conditions = ['official_auto', 'native_eager']
    colors = ['#228833', '#4477AA']
    (out / 'figures').mkdir(exist_ok=True)
    for name, metrics in [
        ('mini20_expanded_repetition', [('word_SRR', 100, 'Word adjacent SRR (%)'), ('token_SRR', 100, 'Token adjacent SRR (%)'),
                                    ('word_ARR', 100, 'Word adjacent ARR (%)'), ('word_seqrep4', 100, 'Word seq_rep4 (%)')]),
        ('mini20_expanded_length_forward', [('length_mean', 1, 'Effective tokens (mean)'), ('forward_mean', 1, 'Actual forwards (mean)'),
                                        ('cap_reached_or_exceeded_n', 1, 'Outputs reaching native length cap'), ('word_MRL_max', 1, 'Maximum adjacent word run')])]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        for ax, (key, scale, label) in zip(axes.flat, metrics):
            maximum = 0
            for j, c in enumerate(conditions):
                summaries = [stats['datasets'][d]['conditions'][c]['tasks'][t] for d, t in groups]
                values = [s[key] * scale if s[key] is not None else float('nan') for s in summaries]
                maximum = max(maximum, max((v for v in values if v == v), default=0))
                bars = ax.bar([i + (j - .5) * .36 for i in range(5)], values, .36, color=colors[j], label=c)
                labels = [f"{v:.1f}\nn={s['analyzable_n']}" if key.endswith('SRR') else f'{v:.2f}' if scale == 100 else f'{v:.1f}' for v, s in zip(values, summaries)]
                ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
            ax.set(xticks=list(range(5)), xticklabels=['Story (500)', 'QA (100)', 'Math (100)', 'Code (100)', 'Summary (100)'],
                   ylabel=label, ylim=(0, 120 if key.endswith('SRR') else max(1, maximum * 1.35)))
            ax.tick_params(axis='x', labelsize=8)
        axes[0, 0].legend(fontsize=9)
        fig.suptitle('Mini2.0: 900 fixed inputs, 1800 paired native-backend observations\nL512 / B32 / steps32 per block / threshold .7 / seed0; no timing test', fontsize=12)
        for ext in ('png', 'pdf'):
            fig.savefig(out / 'figures' / (name + '.' + ext), dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
