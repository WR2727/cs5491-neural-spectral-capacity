#!/usr/bin/env python3
"""Generate the two publication-style figures included in the CS5491 final report.

Requires matplotlib >= 3.5 (listed in requirements-plot.txt). Core scoring and
evaluation remain dependency-free. Run after `run_final.py` or directly; if
`final_study_results.json` is missing, this script computes it in memory.

Usage:
    python -B generate_figures.py --outdir figures
"""
import argparse
import json
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:  # pragma: no cover - optional plotting dependency guard
    raise SystemExit(
        'Missing optional plotting dependency. Install via: pip install -r requirements-plot.txt'
    ) from exc

from nsc import layer_capacities
from run_final import run_study
from student_score import ALPHA, position_control, preceding_fractions, score


ROOT = Path(__file__).resolve().parent


def configure_style():
    """Set clean academic typography matching Times New Roman report styling."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9.5,
        'axes.titlesize': 10.0,
        'axes.labelsize': 9.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 300,
    })


def plot_fig1_mechanism_and_ranking(study, archive, splits, outdir):
    """Create Figure 1: (a) r_l vs (l-1)/L collinearity; (b) pair decomposition."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={'width_ratios': [1.0, 1.15]})

    # Panel (a): r_l vs (l-1)/L across all non-first layers on both splits
    for split_name, color, label, marker in [
        ('development', '#4C78A8', 'Dev layers (n=826, r=0.9932)', 'o'),
        ('final', '#E45756', 'Final layers (n=844, r=0.9932)', '^'),
    ]:
        xs, ys = [], []
        for arch_id in splits[split_name]:
            caps = layer_capacities(archive[arch_id])
            depth = len(caps)
            r_vec = preceding_fractions(caps)
            p_vec = [i / depth for i in range(depth)]
            xs.extend(p_vec[1:])
            ys.extend(r_vec[1:])
        ax1.scatter(xs, ys, s=9, alpha=0.28, color=color, marker=marker, edgecolors='none', label=label)

    # Highlight the 50M final boundary pair (config_19_j9 front-loaded vs config_10_j5)
    for arch_id, lcolor, lstyle, short in [
        ('config_19_j9', '#B279A2', '-', 'config_19_j9 (front-loaded)'),
        ('config_10_j5', '#2E7D32', '--', 'config_10_j5 (back-loaded)'),
    ]:
        caps = layer_capacities(archive[arch_id])
        depth = len(caps)
        p_vec = [i / depth for i in range(depth)]
        r_vec = preceding_fractions(caps)
        ax1.plot(p_vec, r_vec, color=lcolor, linestyle=lstyle, linewidth=1.35, label=short)

    ax1.plot([0, 1], [0, 1], color='#333333', linestyle=':', linewidth=1.0)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel(r'Normalized layer index $(\ell - 1)/L$')
    ax1.set_ylabel(r'Preceding capacity share $r_\ell$')
    ax1.set_title('(a) Prefix Capacity Share vs. Layer Position')
    ax1.legend(loc='upper left', frameon=True, framealpha=0.9, borderpad=0.3, handletextpad=0.4)
    ax1.grid(True, linestyle=':', linewidth=0.45, alpha=0.6)

    # Panel (b): Cross-width vs Size-controlled Kendall tau_b on Dev and Final
    categories = [
        'Dev\nCross-Width\n(3,749 pairs)',
        'Dev\nSize-Ctrl.\n(180 pairs)',
        'Final\nCross-Width\n(3,745 pairs)',
        'Final\nSize-Ctrl.\n(185 pairs)',
    ]
    methods = [
        ('original_nsc', 'Original NSC / Ablation', '#5C6B73'),
        ('position_example', r'Starter Positional ($\ell/L$)', '#9DB4C0'),
        ('student', 'Capacity Discount (Ours)', '#1D4ED8'),
        ('position_control', r'Position Control ($(\ell-1)/L$)', '#D97706'),
    ]
    x = np.arange(len(categories))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    dev_p = study['diagnostics']['development']['pair_decomposition']
    fin_p = study['diagnostics']['final']['pair_decomposition']

    for (m_key, m_label, m_color), offset in zip(methods, offsets):
        vals = [
            dev_p['cross_width_pairs'][m_key]['tau_b'],
            dev_p['size_controlled_pairs'][m_key]['tau_b'],
            fin_p['cross_width_pairs'][m_key]['tau_b'],
            fin_p['size_controlled_pairs'][m_key]['tau_b'],
        ]
        bars = ax2.bar(x + offset, vals, width=width, color=m_color, label=m_label, edgecolor='white', linewidth=0.4)
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=6.3,
                rotation=90,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8.0)
    ax2.set_ylim(0.20, 1.30)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel(r"Kendall's $\tau_b$ vs. negative PPL ($\uparrow$)")
    ax2.set_title('(b) Cross-Width Gain vs. Size-Controlled Parity')
    ax2.legend(loc='upper right', frameon=True, framealpha=0.92, borderpad=0.28, fontsize=7.1, ncol=2)
    ax2.grid(True, axis='y', linestyle=':', linewidth=0.45, alpha=0.6)

    fig.tight_layout(pad=0.6, w_pad=1.2)
    png_path = outdir / 'fig1_mechanism_and_ranking.png'
    pdf_path = outdir / 'fig1_mechanism_and_ranking.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path


def plot_fig2_selection_and_embeddings(study, archive, resources, final_labels, splits, outdir):
    """Create Figure 2: (a) Held-out final score vs test PPL & AdaEmb; (b) selection regret."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={'width_ratios': [1.05, 1.1]})

    # Panel (a): Final split Capacity Discount score vs Test PPL colored by d_embed
    fin_keys = splits['final']
    embed_styles = {
        128: ('#E45756', 'o', r'$d_{\mathrm{emb}}=128$ (small AdaEmb)'),
        256: ('#4C78A8', 's', r'$d_{\mathrm{emb}}=256$'),
        512: ('#2E7D32', '^', r'$d_{\mathrm{emb}}=512$ (large AdaEmb)'),
    }
    for d_emb, (color, marker, label) in embed_styles.items():
        sub_s, sub_p = [], []
        for k in fin_keys:
            if archive[k]['d_embed'] == d_emb:
                sub_s.append(score(archive[k], ALPHA))
                sub_p.append(final_labels[k]['test_ppl'])
        ax1.scatter(sub_s, sub_p, s=22, alpha=0.80, color=color, marker=marker,
                    edgecolors='white', linewidth=0.3, label=label)

    # Annotate key 30M and 50M oracle vs top-1 picks in clear whitespace regions
    callouts = [
        ('config_13_j1', '30M NSC Top-1\n(30.81, AdaEmb 3.5M)', (1150, 48.0)),
        ('config_10_j5', '50M Ours Top-1\n(27.67, AdaEmb 4.4M)', (2250, 38.5)),
        ('config_13_j4', '30M Oracle\n(29.18, AdaEmb 17.0M)', (145, 28.5)),
        ('config_3_j4', '50M Oracle (26.29, AdaEmb 8.7M)', (380, 22.4)),
    ]
    for arch_id, text, text_xy in callouts:
        sx = score(archive[arch_id], ALPHA)
        py = final_labels[arch_id]['test_ppl']
        ax1.annotate(
            text,
            xy=(sx, py),
            xytext=text_xy,
            textcoords='data',
            fontsize=6.6,
            arrowprops={'arrowstyle': '->', 'lw': 0.65, 'color': '#333333'},
            bbox={'boxstyle': 'round,pad=0.18', 'fc': '#FFFDF7', 'ec': '#BBBBBB', 'lw': 0.45},
        )

    ax1.set_xscale('log')
    ax1.set_xlim(75, 16500)
    ax1.set_ylim(20.5, 76.5)
    ax1.set_xlabel(r'Frozen capacity-discount score $S_2$ (log scale)')
    ax1.set_ylabel(r'Held-out test perplexity ($\downarrow$)')
    ax1.set_title('(a) Held-Out Test PPL vs. Score & Embedding Size')
    ax1.legend(loc='upper right', frameon=True, framealpha=0.92, borderpad=0.28, fontsize=7.2)
    ax1.grid(True, which='both', linestyle=':', linewidth=0.45, alpha=0.6)

    # Panel (b): Mean selection regret at k=1 across all four caps on Dev and Final
    caps_labels = ['10M', '20M', '30M', '50M']
    x = np.arange(len(caps_labels))
    bar_w = 0.15
    series = [
        ('original_nsc', 'Original NSC', '#5C6B73', -2.0 * bar_w),
        ('student', 'Capacity Discount', '#1D4ED8', -1.0 * bar_w),
        ('position_control', 'Position Control', '#D97706', 0.0 * bar_w),
        ('reported_parameters', 'Total Params', '#7E57C2', 1.0 * bar_w),
        ('reference_flops', 'Ref. FLOPs', '#2A9D8F', 2.0 * bar_w),
    ]
    fin_k1 = [e for e in study['final']['selection'] if e['k'] == 1]
    dev_k1 = [e for e in study['development']['selection'] if e['k'] == 1]

    for m_key, m_label, m_color, off in series:
        fin_reg = [e['methods'][m_key]['mean_regret'] for e in fin_k1]
        ax2.bar(x + off, fin_reg, width=bar_w, color=m_color, label=f'{m_label} (Final)',
                edgecolor='white', linewidth=0.4)
        dev_reg = [e['methods'][m_key]['mean_regret'] for e in dev_k1]
        ax2.scatter(x + off, dev_reg, s=16, facecolors='white', edgecolors=m_color,
                    linewidths=1.1, zorder=5)

    # Dummy marker entry explaining open circles = Development k=1 regret
    ax2.scatter([], [], s=16, facecolors='white', edgecolors='#333333', linewidths=1.1,
                label='Open markers: Dev k=1')

    ax2.set_xticks(x)
    ax2.set_xticklabels([f'{c}\n(pool {e["eligible"]})' for c, e in zip(caps_labels, fin_k1)])
    ax2.set_ylim(-0.3, 11.7)
    ax2.set_yticks([0, 2, 4, 6, 8])
    ax2.set_xlabel('Archived total-parameter cap (Final split pool size)')
    ax2.set_ylabel(r'Top-1 selection regret in PPL ($\downarrow$)')
    ax2.set_title('(b) Top-1 Selection Regret (Bars: Final, Dots: Dev)')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.92, borderpad=0.28, fontsize=6.9, ncol=2)
    ax2.grid(True, axis='y', linestyle=':', linewidth=0.45, alpha=0.6)

    fig.tight_layout(pad=0.6, w_pad=1.2)
    png_path = outdir / 'fig2_selection_and_embeddings.png'
    pdf_path = outdir / 'fig2_selection_and_embeddings.pdf'
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path


def main():
    """Generate both report figures from the verified study outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'final_study_results.json',
                        help='Path to final_study_results.json (computed if absent).')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'figures',
                        help='Output directory for PNG and PDF figures.')
    args = parser.parse_args()

    if args.study.exists():
        study = json.loads(args.study.read_text(encoding='utf-8'))
    else:
        study = run_study()

    data_dir = ROOT / 'data'
    archive = json.loads((data_dir / 'architectures.json').read_text(encoding='utf-8'))
    resources = json.loads((data_dir / 'resources.json').read_text(encoding='utf-8'))
    splits = json.loads((data_dir / 'splits.json').read_text(encoding='utf-8'))
    final_labels = json.loads((data_dir / 'final_labels.json').read_text(encoding='utf-8'))

    args.outdir.mkdir(parents=True, exist_ok=True)
    configure_style()
    fig1 = plot_fig1_mechanism_and_ranking(study, archive, splits, args.outdir)
    fig2 = plot_fig2_selection_and_embeddings(study, archive, resources, final_labels, splits, args.outdir)
    print(f'Generated {fig1}')
    print(f'Generated {fig2}')


if __name__ == '__main__':
    main()
