#!/usr/bin/env python3
"""Optimise global structural parameters and state-specific sigma_grw values.

For each log setting and global structural configuration c = (phi, omega,
w_sd_hyper), WIS is averaged over valid reference dates and horizons for each
state/sigma cell. The optimisation then computes

    total(c) = sum_state min_sigma mean_WIS(c, state, sigma)

and selects the structural configuration with the smallest total. Thus the
structural parameters are shared across states, while sigma_grw is constant
over time but may differ between states.
"""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd


STRUCTURAL_COLUMNS = ['phi', 'omega', 'w_sd_hyper']
CANDIDATE_COLUMNS = STRUCTURAL_COLUMNS + ['sigma_grw']
PANEL_COLUMNS = ['reference_date', 'horizon']
INPUT_COLUMNS = [
    'log_transform', 'season', *CANDIDATE_COLUMNS, *PANEL_COLUMNS,
    'location', 'WIS',
]


def load_accuracy(path, season=None):
    """Read the required accuracy columns without losing location leading zeros."""
    data = pd.read_csv(path, usecols=INPUT_COLUMNS, dtype={'location': str})
    if data.empty:
        raise ValueError(f'No accuracy rows found in {path}')
    if season is not None:
        data = data[data['season'].astype(str) == str(season)].copy()
        if data.empty:
            raise ValueError(f'No rows found for season {season!r}')
    seasons = data['season'].unique()
    if len(seasons) != 1:
        raise ValueError(
            f'Expected one season, found {len(seasons)}; pass --season to select one'
        )
    log_values = set(data['log_transform'].unique())
    if not log_values.issubset({False, True}):
        raise ValueError(f'Unexpected log_transform values: {log_values}')
    data['WIS'] = pd.to_numeric(data['WIS'], errors='raise')
    return data


def report_missing_structural_configs(data):
    """Warn about structural triples absent from the supplied accuracy file."""
    observed_frame = data[STRUCTURAL_COLUMNS].drop_duplicates()
    observed = set(observed_frame.itertuples(index=False, name=None))
    values = [sorted(data[column].unique()) for column in STRUCTURAL_COLUMNS]
    missing = sorted(set(product(*values)) - observed)
    if missing:
        print(
            f'Warning: {len(missing)} structural configuration(s) are absent; '
            'they cannot be selected from this file.',
            file=sys.stderr,
        )
        for configuration in missing:
            print(
                '  ' + ', '.join(
                    f'{column}={value}'
                    for column, value in zip(STRUCTURAL_COLUMNS, configuration)
                ),
                file=sys.stderr,
            )

    sigma_values = set(data['sigma_grw'].unique())
    sigma_coverage = data.groupby(STRUCTURAL_COLUMNS)['sigma_grw'].nunique()
    incomplete = sigma_coverage[sigma_coverage != len(sigma_values)]
    if not incomplete.empty:
        print(
            f'Warning: {len(incomplete)} observed structural configuration(s) '
            'do not contain every sigma_grw value.',
            file=sys.stderr,
        )


def validate_common_support(data):
    """Require identical valid origin/horizon support for all candidates in a state."""
    candidate_ids = data.groupby(CANDIDATE_COLUMNS, sort=False).ngroup()
    n_candidates = candidate_ids.nunique()
    if n_candidates == 0:
        raise ValueError('No candidate configurations found')

    valid_mask = data['WIS'].notna()
    valid = data.loc[valid_mask, ['location', *PANEL_COLUMNS]].copy()
    valid['candidate_id'] = candidate_ids.loc[valid_mask]
    support_counts = valid.groupby(['location', *PANEL_COLUMNS])['candidate_id'].nunique()
    incomplete = support_counts[support_counts != n_candidates]
    if not incomplete.empty:
        examples = incomplete.head(5).to_string()
        raise ValueError(
            'Valid WIS origin/horizon coverage differs between candidate '
            'configurations within at least one state. Refusing to compare '
            f'means with different support. Examples:\n{examples}'
        )


def optimise_log_transform(data, log_transform, top_n=None):
    """Optimise one log setting and return ranked assignments and structural scores."""
    if top_n is not None and top_n < 1:
        raise ValueError('top_n must be at least 1')
    mode_data = data[data['log_transform'] == log_transform].copy()
    if mode_data.empty:
        raise ValueError(f'No rows found for log_transform={log_transform}')
    validate_common_support(mode_data)

    season = mode_data['season'].iloc[0]
    cell_columns = CANDIDATE_COLUMNS + ['location']
    cell_scores = mode_data.groupby(cell_columns, as_index=False).agg(
        state_mean_WIS=('WIS', 'mean'),
        valid_scores=('WIS', 'count'),
    )
    if cell_scores['state_mean_WIS'].isna().any():
        raise ValueError('At least one state/candidate cell has no valid WIS scores')

    # For a fixed global structural configuration, sigma optimisation decomposes
    # by state. Sort by score and then sigma for deterministic tie-breaking.
    state_keys = STRUCTURAL_COLUMNS + ['location']
    cell_scores = cell_scores.sort_values(
        state_keys + ['state_mean_WIS', 'sigma_grw'], kind='stable'
    )
    state_optima = cell_scores.drop_duplicates(state_keys, keep='first').copy()

    expected_n_states = mode_data['location'].nunique()
    state_counts = state_optima.groupby(STRUCTURAL_COLUMNS)['location'].nunique()
    incomplete = state_counts[state_counts != expected_n_states]
    if not incomplete.empty:
        raise ValueError(
            'Every structural configuration must have scores for the same states; '
            f'expected {expected_n_states} states per configuration'
        )

    structural_scores = state_optima.groupby(STRUCTURAL_COLUMNS, as_index=False).agg(
        optimised_total_WIS=('state_mean_WIS', 'sum'),
        mean_state_WIS=('state_mean_WIS', 'mean'),
        n_states=('location', 'nunique'),
    )
    structural_scores.insert(0, 'season', season)
    structural_scores.insert(0, 'log_transform', log_transform)
    structural_scores = structural_scores.sort_values(
        ['optimised_total_WIS', *STRUCTURAL_COLUMNS], kind='stable'
    ).reset_index(drop=True)
    structural_scores.insert(2, 'rank', np.arange(1, len(structural_scores) + 1))
    structural_scores['selected'] = structural_scores['rank'] == 1

    # Join every state optimum to the structural ranking. Filtering by top_n
    # happens only after ranking, so ranks always match structural_config_scores.csv.
    rank_columns = ['log_transform', 'season', *STRUCTURAL_COLUMNS]
    assignments = state_optima.copy()
    assignments.insert(0, 'season', season)
    assignments.insert(0, 'log_transform', log_transform)
    assignments = assignments.merge(
        structural_scores[
            ['log_transform', 'season', 'rank', *STRUCTURAL_COLUMNS, 'optimised_total_WIS']
        ],
        on=rank_columns,
        how='left',
        validate='many_to_one',
    )
    if assignments['rank'].isna().any():
        raise RuntimeError('Could not match every assignment to its structural rank')
    if top_n is not None:
        assignments = assignments[assignments['rank'] <= top_n].copy()
    assignments = assignments[
        [
            'log_transform', 'season', 'rank', *STRUCTURAL_COLUMNS, 'location',
            'sigma_grw', 'state_mean_WIS', 'valid_scores', 'optimised_total_WIS',
        ]
    ].sort_values(['rank', 'location'])
    return assignments, structural_scores


def optimise_accuracy(data, log_values=(False, True), top_n=None):
    """Run the nested optimisation, optionally writing only the top N per log setting."""
    assignment_frames = []
    structural_frames = []
    for log_transform in log_values:
        assignments, structural_scores = optimise_log_transform(
            data, log_transform, top_n=top_n
        )
        assignment_frames.append(assignments)
        structural_frames.append(structural_scores)
        best = structural_scores.iloc[0]
        print(
            f'log_transform={log_transform}: '
            + ', '.join(f'{column}={best[column]}' for column in STRUCTURAL_COLUMNS)
            + f', total_WIS={best["optimised_total_WIS"]:.12g}, '
            + f'states={int(best["n_states"])}'
        )
    assignments = pd.concat(assignment_frames, ignore_index=True).sort_values(
        ['log_transform', 'rank', 'location']
    ).reset_index(drop=True)
    structural_scores = pd.concat(structural_frames, ignore_index=True).sort_values(
        ['log_transform', 'rank']
    ).reset_index(drop=True)
    return assignments, structural_scores


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input', type=Path, default=script_dir / 'accuracy.csv',
        help='Accuracy CSV to read (default: accuracy.csv beside this script)',
    )
    parser.add_argument(
        '--output-dir', type=Path, default=script_dir,
        help='Directory for the two output CSVs (default: script directory)',
    )
    parser.add_argument(
        '--log-transform', choices=['both', 'false', 'true'], default='both',
        help='Optimise non-log WIS, log1p-scale WIS, or both independently',
    )
    parser.add_argument(
        '--top-n', type=int, metavar='N', default=None,
        help='Write assignments only for the top N structural configurations per log setting (default: all)',
    )
    parser.add_argument('--season', help='Season to select if the input contains several')
    args = parser.parse_args()
    if args.top_n is not None and args.top_n < 1:
        parser.error('--top-n must be at least 1')
    return args


def main():
    args = parse_args()
    print(f'Reading {args.input}...', flush=True)
    data = load_accuracy(args.input, season=args.season)
    report_missing_structural_configs(data)
    log_values = {
        'both': (False, True),
        'false': (False,),
        'true': (True,),
    }[args.log_transform]
    assignments, structural_scores = optimise_accuracy(
        data, log_values, top_n=args.top_n
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = args.output_dir / 'state_sigma_assignments.csv'
    structural_path = args.output_dir / 'structural_config_scores.csv'
    assignments.to_csv(assignments_path, index=False)
    structural_scores.to_csv(structural_path, index=False)
    limit = 'all configurations' if args.top_n is None else f'top {args.top_n} per log setting'
    print(f'Wrote {assignments_path} ({len(assignments)} rows; {limit})')
    print(f'Wrote {structural_path}')


if __name__ == '__main__':
    main()
