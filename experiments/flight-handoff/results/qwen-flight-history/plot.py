"""Draw the matched deployment-history comparison from the published trip scores."""

import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


root = Path(__file__).parent
policies = json.loads((root / 'summary.json').read_text())['perPolicy']
fig, ax = plt.subplots(figsize=(7.1, 4.2), layout='constrained')
for method, title, color in [('stitched', 'Joined histories', '#20588b'), ('local', 'Fragment histories', '#a04825')]:
    rates = [mean(policies[f'{method}-{seed}{suffix}']['exactRate'] for seed in (7, 17, 27))
             for suffix in ('', '-local-history')]
    ax.plot([0, 1], rates, color=color, marker='o', markersize=8, linewidth=2.3, label=title, clip_on=False)
    for x, y in enumerate(rates):
        ax.annotate(f'{y:.1%}', (x, y), xytext=(-10 if x == 0 else 10, 0), textcoords='offset points',
                    va='center', ha='right' if x == 0 else 'left', color=color, weight='bold')
ax.set(xlim=(-.25, 1.25), ylim=(-.012, .26), ylabel='Trips completed exactly',
       xticks=[0, 1], xticklabels=['Full action history', 'History resets every two actions'])
ax.set_xlabel('History available to the student during the trip', labelpad=10)
ax.set_yticks([0, .05, .1, .15, .2, .25])
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis='y', color='#d9dfe3', linewidth=.7)
ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.spines['bottom'].set_color('#9ba7ad')
ax.tick_params(axis='both', length=0, pad=6)
ax.legend(title='Training data', loc='upper center', ncols=2, frameon=False)
fig.suptitle('Training and deployment history on 72 unseen flights', fontsize=14, fontweight='bold')
fig.savefig(root / 'history-comparison.png', dpi=180, facecolor='white')
