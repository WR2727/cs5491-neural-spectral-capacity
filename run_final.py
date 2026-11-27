#!/usr/bin/env python3
"""Reproduce the complete CS5491 Group G032 final study (development + held-out final).

Python 3.9+, standard library only. This script leaves all milestone scoring and
evaluation modules untouched and executes:
  1. Full starter numerical, split-separation, and SHA-256 data-integrity checks
     (including data/final_labels.json).
  2. Synthetic mechanism and limiting-case checks across all 200 architectures,
     reporting diagnostics at both alpha = 1.0 and the frozen alpha = 2.0.
  3. Development-split coefficient sweep and verification against expected_development.json.
  4. Frozen evaluation on the 100 held-out final architectures (writing final_results.json).
  5. Diagnostic decompositions used in the final report:
       - layer-wise collinearity between r_l and (l - 1) / L,
       - cross-width vs. same-width vs. size-controlled pair concordance,
       - restricted-pair flips among baseline, capacity discount, and position control,
       - top-3 feasible candidates and adaptive-embedding resource breakdowns per cap.

Usage:
    python -B run_final.py --output final_study_results.json
"""
import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time

from check_starter import check_starter
from evaluate import BUDGETS, canonical, correlation, evaluate, pair_summary
from nsc import capacity_components, layer_capacities, original_nsc, position_example, resource_estimate
from run_milestone import check_mechanism, compare_starter, scoring_times
from student_score import ALPHA, ALPHA_GRID, ablation, position_control, preceding_fractions, score


ROOT = Path(__file__).resolve().parent
STUDENT = ROOT / 'student_score.py'


def synthetic_interventions_for_alpha(alpha):
    """Compute synthetic reorder and later-layer widening diagnostics at a given alpha.

    Parameters
    ----------
    alpha : float
        Nonnegative FFN discount coefficient.

    Returns
    -------
    dict
        Scores and layer-2 multipliers for the two-layer reorder pair and
        three-layer suffix-widening pair.
    """
    first = {'d_model': 128, 'n_layer': 2, 'n_head': 4, 'd_inner': [256, 512]}
    reversed_ffn = dict(first, d_inner=[512, 256])
    reorder = []
    for cfg in (first, reversed_ffn):
        caps = layer_capacities(cfg)
        frac = preceding_fractions(caps)[1]
        reorder.append({
            'ffn_widths': cfg['d_inner'],
            'original_nsc': original_nsc(cfg),
            'position_example': position_example(cfg),
            'score': score(cfg, alpha),
            'position_control': position_control(cfg, alpha),
            'ablation': ablation(cfg),
            'layer2_prefix_nsc': caps[0],
            'layer2_fraction': frac,
            'layer2_ffn_multiplier': 1.0 / (1.0 + alpha * frac),
            'position_layer2_ffn_multiplier': 1.0 / (1.0 + alpha / len(caps)),
            **resource_estimate(cfg),
        })

    fixed_prefix = {'d_model': 128, 'n_layer': 3, 'n_head': 4, 'd_inner': [256, 512, 256]}
    larger_suffix = dict(fixed_prefix, d_inner=[256, 512, 1024])
    suffix = []
    for cfg in (fixed_prefix, larger_suffix):
        caps = layer_capacities(cfg)
        frac = preceding_fractions(caps)[1]
        att, ffn = capacity_components(cfg)[1]
        suffix.append({
            'ffn_widths': cfg['d_inner'],
            'total_nsc': original_nsc(cfg),
            'position_example': position_example(cfg),
            'ablation': ablation(cfg),
            'layer2_prefix_nsc': caps[0],
            'layer2_fraction': frac,
            'layer2_ffn_multiplier': 1.0 / (1.0 + alpha * frac),
            'position_layer2_ffn_multiplier': 1.0 / (1.0 + alpha / len(caps)),
            'layer2_ffn_discounted': ffn / (1.0 + alpha * frac),
            'layer2_attention': att,
            'score': score(cfg, alpha),
            'position_control': position_control(cfg, alpha),
            **resource_estimate(cfg),
        })
    return {'alpha': alpha, 'reorder': reorder, 'suffix_intervention': suffix}


def analyze_collinearity(configs):
    """Measure agreement between relative preceding capacity r_l and (l - 1) / L.

    Layer 1 has r_1 = 0 and (1 - 1) / L = 0 identically for every architecture,
    so statistics are reported over non-first layers (l >= 2) to avoid inflating
    agreement with trivial structural zeros.
    """
    abs_diffs = []
    r_values = []
    pos_values = []
    for cfg in configs:
        totals = layer_capacities(cfg)
        depth = len(totals)
        r_vec = preceding_fractions(totals)
        p_vec = [idx / depth for idx in range(depth)]
        for r_val, p_val in zip(r_vec[1:], p_vec[1:]):
            abs_diffs.append(abs(r_val - p_val))
            r_values.append(r_val)
            pos_values.append(p_val)
    return {
        'non_first_layers': len(abs_diffs),
        'pearson_r': correlation(r_values, pos_values),
        'mean_abs_diff': statistics.mean(abs_diffs),
        'median_abs_diff': statistics.median(abs_diffs),
        'max_abs_diff': max(abs_diffs),
    }


def analyze_split_diagnostics(split_name, archive, resources, keys, labels, label_field, alpha):
    """Build pair-decomposition, restricted-flip, and top-k candidate diagnostics."""
    ppl = [labels[k][label_field] for k in keys]
    quality = [-v for v in ppl]
    total = [resources[k]['total'] for k in keys]

    method_scores = {
        'original_nsc': [canonical(original_nsc(archive[k])) for k in keys],
        'position_example': [canonical(position_example(archive[k])) for k in keys],
        'student': [canonical(score(archive[k], alpha)) for k in keys],
        'position_control': [canonical(position_control(archive[k], alpha)) for k in keys],
        'reported_parameters': total,
        'reference_flops': [resource_estimate(archive[k])['reference_flops_per_token'] for k in keys],
    }

    all_pairs = [(i, j) for i in range(len(keys)) for j in range(i)]
    cross_width = [(i, j) for i, j in all_pairs
                   if archive[keys[i]]['d_model'] != archive[keys[j]]['d_model']]
    same_width = [(i, j) for i, j in all_pairs
                  if archive[keys[i]]['d_model'] == archive[keys[j]]['d_model']]
    size_controlled = [(i, j) for i, j in same_width
                       if min(total[i], total[j]) / max(total[i], total[j]) >= 0.90]

    subsets = {
        'all_pairs': all_pairs,
        'cross_width_pairs': cross_width,
        'same_width_pairs': same_width,
        'size_controlled_pairs': size_controlled,
    }
    pair_decomposition = {
        subset_name: {
            m_name: pair_summary(vals, quality, pair_list)
            for m_name, vals in method_scores.items()
        }
        for subset_name, pair_list in subsets.items()
    }

    # Record every size-controlled pair where original_nsc, student, and position_control disagree.
    disagreements = []
    for i, j in size_controlled:
        s0_i, s0_j = method_scores['original_nsc'][i], method_scores['original_nsc'][j]
        st_i, st_j = method_scores['student'][i], method_scores['student'][j]
        po_i, po_j = method_scores['position_control'][i], method_scores['position_control'][j]
        cmp_s0 = (s0_i > s0_j) - (s0_i < s0_j)
        cmp_st = (st_i > st_j) - (st_i < st_j)
        cmp_po = (po_i > po_j) - (po_i < po_j)
        if len({cmp_s0, cmp_st, cmp_po}) > 1:
            cmp_q = (quality[i] > quality[j]) - (quality[i] < quality[j])
            disagreements.append({
                'pair': [keys[i], keys[j]],
                'd_model': archive[keys[i]]['d_model'],
                'depths': [archive[keys[i]]['n_layer'], archive[keys[j]]['n_layer']],
                'total_parameters': [total[i], total[j]],
                'ppl': [ppl[i], ppl[j]],
                'original_nsc': [s0_i, s0_j],
                'student': [st_i, st_j],
                'position_control': [po_i, po_j],
                'concordant_flags': {
                    'original_nsc': cmp_s0 == cmp_q,
                    'student': cmp_st == cmp_q,
                    'position_control': cmp_po == cmp_q,
                },
            })

    def profile(idx):
        arch_id = keys[idx]
        cfg = archive[arch_id]
        res = resources[arch_id]
        return {
            'id': arch_id,
            label_field: ppl[idx],
            'd_model': cfg['d_model'],
            'n_layer': cfg['n_layer'],
            'd_embed': cfg['d_embed'],
            'div_val': cfg['div_val'],
            'total_parameters': res['total'],
            'nonembedding_parameters': res['nonembedding'],
            'adaptive_embedding_parameters': res['AdaEmb'],
            'original_nsc': method_scores['original_nsc'][idx],
            'student': method_scores['student'][idx],
            'position_control': method_scores['position_control'][idx],
            'position_example': method_scores['position_example'][idx],
            'reference_flops': method_scores['reference_flops'][idx],
        }

    budget_profiles = []
    for budget in BUDGETS:
        pool = [i for i, sz in enumerate(total) if sz <= budget]
        oracle_idx = min(pool, key=lambda i: ppl[i])
        top3_by_method = {}
        for m_name, vals in method_scores.items():
            ordered = sorted(pool, key=lambda i: vals[i], reverse=True)[:3]
            top3_by_method[m_name] = [profile(i) for i in ordered]
        budget_profiles.append({
            'parameter_cap': budget,
            'eligible': len(pool),
            'oracle': profile(oracle_idx),
            'top3_candidates': top3_by_method,
        })

    return {
        'split': split_name,
        'collinearity': analyze_collinearity([archive[k] for k in keys]),
        'pair_decomposition': pair_decomposition,
        'size_controlled_disagreements': disagreements,
        'budget_candidate_profiles': budget_profiles,
    }


def run_study(final_eval_output=ROOT / 'final_results.json'):
    """Execute all checks, evaluations, and diagnostic analyses for both splits."""
    wall_start = time.perf_counter()
    check_starter(development_only=False)

    data_dir = ROOT / 'data'
    archive = json.loads((data_dir / 'architectures.json').read_text(encoding='utf-8'))
    resources = json.loads((data_dir / 'resources.json').read_text(encoding='utf-8'))
    splits = json.loads((data_dir / 'splits.json').read_text(encoding='utf-8'))
    dev_labels = json.loads((data_dir / 'development_labels.json').read_text(encoding='utf-8'))
    final_labels = json.loads((data_dir / 'final_labels.json').read_text(encoding='utf-8'))

    dev_keys = splits['development']
    final_keys = splits['final']
    assert len(dev_keys) == 100 and len(final_keys) == 100
    assert not (set(dev_keys) & set(final_keys))
    assert set(dev_labels) == set(dev_keys)
    assert set(final_labels) == set(final_keys)
    assert all(math.isfinite(final_labels[k]['test_ppl']) and final_labels[k]['test_ppl'] > 0
               for k in final_keys)

    all_configs = [archive[k] for k in dev_keys + final_keys]
    check_mechanism(all_configs)
    mechanism_alpha1 = synthetic_interventions_for_alpha(1.0)
    mechanism_alpha2 = synthetic_interventions_for_alpha(ALPHA)
    print(f'PASS: mechanism checks and exact baseline recovery on all {len(all_configs)} archived designs.')

    dev_grid_panels = {alpha: evaluate('development', STUDENT, alpha=alpha) for alpha in ALPHA_GRID}
    compare_starter(dev_grid_panels[0.0])
    dev_ranks = {
        alpha: {name: panel['ranking'][name] for name in ('student', 'position_control')}
        for alpha, panel in dev_grid_panels.items()
    }
    best_dev_alpha = {
        name: max(ALPHA_GRID, key=lambda a: (dev_ranks[a][name]['spearman_rho'], -a))
        for name in ('student', 'position_control')
    }
    assert ALPHA == best_dev_alpha['student'] == 2.0

    dev_eval = evaluate('development', STUDENT)
    final_eval = evaluate('final', STUDENT)
    if final_eval_output is not None:
        final_eval_output.write_text(
            json.dumps(final_eval, indent=2, allow_nan=False) + '\n',
            encoding='utf-8',
        )

    dev_diagnostics = analyze_split_diagnostics(
        'development', archive, resources, dev_keys, dev_labels, 'valid_ppl', ALPHA
    )
    final_diagnostics = analyze_split_diagnostics(
        'final', archive, resources, final_keys, final_labels, 'test_ppl', ALPHA
    )

    dev_timings = scoring_times([archive[k] for k in dev_keys], ALPHA)
    final_timings = scoring_times([archive[k] for k in final_keys], ALPHA)

    return {
        'runtime': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'development_scoring_seconds': dev_timings,
            'final_scoring_seconds': final_timings,
            'wall_seconds': time.perf_counter() - wall_start,
        },
        'frozen_alpha': ALPHA,
        'best_development_alpha': best_dev_alpha,
        'synthetic_checks': {
            'panel_checked': len(all_configs),
            'alpha_1': mechanism_alpha1,
            'alpha_2': mechanism_alpha2,
        },
        'development_grid': [
            {'alpha': alpha, 'ranking': dev_ranks[alpha]} for alpha in ALPHA_GRID
        ],
        'development': dev_eval,
        'final': final_eval,
        'diagnostics': {
            'development': dev_diagnostics,
            'final': final_diagnostics,
        },
    }


def print_summary(study):
    """Print concise synthetic, ranking, and selection summaries to stdout."""
    syn1 = study['synthetic_checks']['alpha_1']
    syn2 = study['synthetic_checks']['alpha_2']
    print('\n=== SYNTHETIC COUNTERFACTUAL CHECKS (d=128, H=4; unlabeled score checks) ===')
    for r1, r2 in zip(syn1['reorder'], syn2['reorder']):
        print(f"  2-layer reorder {r2['ffn_widths']}: S0={r2['original_nsc']:.3f}  "
              f"Teach={r2['position_example']:.3f}  S1/Pos1={r1['score']:.3f}/{r1['position_control']:.3f}  "
              f"S2/Pos2={r2['score']:.3f}/{r2['position_control']:.3f}  "
              f"r2={r2['layer2_fraction']:.3f} (mult {r1['layer2_ffn_multiplier']:.3f}/{r2['layer2_ffn_multiplier']:.3f})")
    for s1, s2 in zip(syn1['suffix_intervention'], syn2['suffix_intervention']):
        print(f"  3-layer suffix  {s2['ffn_widths']}: S0={s2['total_nsc']:.3f}  "
              f"Teach={s2['position_example']:.3f}  S1/Pos1={s1['score']:.3f}/{s1['position_control']:.3f}  "
              f"S2/Pos2={s2['score']:.3f}/{s2['position_control']:.3f}  "
              f"r2={s2['layer2_fraction']:.3f} (mult {s1['layer2_ffn_multiplier']:.3f}/{s2['layer2_ffn_multiplier']:.3f})")

    for split_name in ('development', 'final'):
        panel = study[split_name]
        ctrl_pairs = panel['ranking']['original_nsc']['size_controlled_pairs']['pairs']
        print(f"\n=== {split_name.upper()} SPLIT ({panel['architectures']} architectures, "
              f"{ctrl_pairs} size-controlled pairs, metric={panel['label']}) ===")
        for m_name, stats in panel['ranking'].items():
            rho = stats['spearman_rho']
            tau = stats['all_pairs']['tau_b']
            ctau = stats['size_controlled_pairs']['tau_b']
            conc = stats['size_controlled_pairs']['concordant']
            ties = stats['all_pairs']['score_only_ties']
            print(f"  {m_name:20s} rho={rho:.6f}  tau_b={tau:.6f}  "
                  f"ctrl_tau_b={ctau:.6f} ({conc}/{ctrl_pairs})  ties={ties}")
        print('  Budgeted selection mean best PPL (regret):')
        for entry in panel['selection']:
            cap_m = entry['parameter_cap'] // 1_000_000
            k = entry['k']
            m = entry['methods']
            print(f"    Cap {cap_m:2d}M k={k} (pool={entry['eligible']:2d}, oracle={entry['oracle_ppl']:.2f}): "
                  f"NSC={m['original_nsc']['mean_best_ppl']:.2f}({m['original_nsc']['mean_regret']:.2f})  "
                  f"Ours={m['student']['mean_best_ppl']:.2f}({m['student']['mean_regret']:.2f})  "
                  f"Pos={m['position_control']['mean_best_ppl']:.2f}({m['position_control']['mean_regret']:.2f})  "
                  f"Params={m['reported_parameters']['mean_best_ppl']:.2f}({m['reported_parameters']['mean_regret']:.2f})  "
                  f"FLOPs={m['reference_flops']['mean_best_ppl']:.2f}({m['reference_flops']['mean_regret']:.2f})  "
                  f"Rand={m['random']['mean_best_ppl']:.2f}+/-{m['random']['sd_best_ppl']:.2f}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'final_study_results.json',
                        help='Output path for the combined development + final JSON summary.')
    parser.add_argument('--final-output', type=Path, default=ROOT / 'final_results.json',
                        help='Output path for the standalone evaluate.py --split final JSON.')
    args = parser.parse_args()
    study = run_study(final_eval_output=args.final_output)
    args.output.write_text(json.dumps(study, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print_summary(study)
    print(f"\nWrote standalone final evaluation: {args.final_output}")
    print(f"Wrote complete study results:     {args.output}")


if __name__ == '__main__':
    main()
