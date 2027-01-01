"""
A script to compute the Weighted Interval Score (WIS) and Mean Absolute Error (MAE) accuracy metric for a hyperoptimisation

"""

# packages needed
import re
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# point to simulations
abs_dir = os.path.dirname(os.path.abspath(__file__))
sim_path = os.path.join(abs_dir, '')
data_path = os.path.join(abs_dir, 'NHSN-HRD_reference-date-2026-12-26_gathered-2026-12-23-17-05-32.parquet.gzip')

# start of evaluation
season = '2026-2027'
eval_start_date = datetime(2026, 10, 1)
eval_end_date = datetime(2027, 1, 1)


# helper functions
def compute_WIS(simout, data):
    """
    Compute the WIS of a simulation in Hubverse format `simout` on groundtruth `data`.

    Input
    -----

    - simout: pd.DataFrame
        - Simulation in Hubverse format.
        - Columns: 'reference_date', 'target', 'horizon', 'location', 'output_type', 'output_type_id', 'target_end_date', 'value'. 

    - data: pd.Series
        - Groundtruth data. Indexed on 'date'. No location.

    Output
    ------

    - WIS: pd.DataFrame
        - Columns: 'reference_date', 'horizon'
    """

    # get metadata
    reference_dates = simout['reference_date'].unique()
    horizon = simout['horizon'].unique()
    quantiles = [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    # pre-allocate output dataframe
    idx = pd.MultiIndex.from_product([reference_dates, horizon], names=['reference_date', 'horizon'])
    WIS = pd.Series(index=idx, name='WIS')

    # Preserve the original early return: only the first reference date is populated.
    if len(reference_dates) == 0:
        return None
    reference_date = reference_dates[0]
    if len(horizon) == 0:
        return WIS

    horizon_float = np.array([float(n) for n in horizon])
    target_dates = [reference_date + timedelta(weeks=n) for n in horizon_float]
    y = np.full(len(horizon), np.nan, dtype=float)
    for j, date in enumerate(target_dates):
        try:
            value = data.loc[date]
        except Exception:
            value = np.nan
        y[j] = value

    # Build a first-row-wins lookup once instead of filtering for every quantile.
    # As in the original function, this lookup is not restricted by reference_date.
    lookup_frame = simout[['target_end_date', 'output_type_id', 'value']].drop_duplicates(
        subset=['target_end_date', 'output_type_id'], keep='first'
    )
    lookup_index = pd.MultiIndex.from_frame(lookup_frame[['target_end_date', 'output_type_id']])
    lookup_values = lookup_frame['value'].to_numpy()
    q = np.asarray(quantiles, dtype=float)
    ids = np.concatenate([q / 2, 1 - q / 2, [0.50]])
    keys = pd.MultiIndex.from_product([target_dates, ids])
    positions = lookup_index.get_indexer(keys)
    selected = np.full(len(keys), np.nan, dtype=float)
    found = positions >= 0
    selected[found] = lookup_values[positions[found]]
    selected = selected.reshape(len(horizon), len(ids))
    lower = selected[:, :len(q)]
    upper = selected[:, len(q):2 * len(q)]
    median = selected[:, 2 * len(q)]

    # Nested where preserves the original if/elif behavior for inverted intervals.
    y_column = y[:, None]
    lower_mask = y_column < lower
    penalty = np.where(
        lower_mask,
        (2 / q) * (lower - y_column),
        np.where(y_column > upper, (2 / q) * (y_column - upper), 0.0),
    )
    interval_scores = (upper - lower) + penalty
    wis_values = (1 / (len(quantiles) + 0.5)) * (
        0.5 * np.abs(y - median) + np.sum((0.5 * q) * interval_scores, axis=1)
    )

    # Assign by label to retain the original index and dtype behavior.
    for j, n in enumerate(horizon):
        WIS.loc[reference_date, float(n)] = wis_values[j]
    return WIS


def get_subfolders(folder_path):
    subfolders = [entry for entry in os.listdir(folder_path)
                  if os.path.isdir(os.path.join(folder_path, entry))]
    subfolders.sort()
    return subfolders


def list_files_in_directory(directory_path):
    files_list = []
    # Get all entries (files and directories) in the directory
    entries = os.listdir(directory_path)
    for entry in entries:
        # Construct the full path to check if it's a file
        full_path = os.path.join(directory_path, entry)
        if os.path.isfile(full_path):
            files_list.append(entry)
    return files_list


def load_data(data_path, eval_start_date):
    """Load and format the target data once for the main process and workers."""
    data = pd.read_parquet(data_path)
    data['date'] = pd.to_datetime(data['date'])
    data = data[data['date'] > eval_start_date]
    data = data.sort_values(by=["date", "fips_state"]).reset_index()[['date', 'fips_state', 'influenza admissions']]
    data["fips_state"] = data["fips_state"].astype(str).str.zfill(2)
    data = data.rename(columns={'fips_state': 'location', 'influenza admissions': 'value'})
    return data


def compute_training_accuracy(training_name, data, sim_path, season, eval_start_date, eval_end_date):
    """Compute all forecast-origin/location scores for one training run."""
    # extract hyperparameter values
    run_id, phi, omega, w_sd_hyper, sigma_grw = re.fullmatch(
        r'(.+?)-phi_([\d.]+)-omega_([\d.]+)-w_sd_hyper_([\d.]+)-sigma_grw_([\d.]+)', training_name
    ).groups()
    phi, omega, w_sd_hyper, sigma_grw = float(phi), float(omega), float(w_sd_hyper), float(sigma_grw)
    # extract subfolders (forecast origins)
    subfolders = get_subfolders(os.path.join(sim_path, f'{training_name}/{season}/'))
    subfolders.sort()
    sf_acc_collect = []
    # loop over forecast origins
    for sf in subfolders:
        # extract reference date
        ref_date = datetime.strptime(sf[15:], "%Y-%m-%d")
        # only use if larger than the eval date
        if ((ref_date >= eval_start_date) & (ref_date <= eval_end_date)):
            # get the forecasts
            forecast = pd.read_csv(os.path.join(sim_path, f'{training_name}/{season}/', sf, f'{ref_date.strftime("%Y-%m-%d")}-Cornell_JHU-SCARCHhierarSIR.csv'), dtype={'location': str}, parse_dates=['reference_date', 'target_end_date'], date_format='%Y-%m-%d')
            # slice right target and metrics
            forecast = forecast[((forecast['target'] == 'wk inc flu hosp') & (forecast['output_type'] == 'quantile'))]
            forecast['output_type_id'] = forecast['output_type_id'].astype(float)
            locations = forecast['location'].unique()
            # loop over locations
            loc_acc_collect = []
            for loc in locations:
                log_collect = []
                for log in [False, True]:
                    # get the corresponding target data
                    d = data[((data['date'].isin(forecast['target_end_date'].unique())) & (data['location'] == loc))][['date', 'value']].set_index('date').squeeze()
                    # prevent collapse to float when there is only one value
                    if isinstance(d, float):
                        d = pd.Series(index=[ref_date], data=d)
                    # slice the right location in forecast; copy so log transformation cannot mutate the source
                    fc = forecast[forecast['location'] == loc].copy()
                    # compute the WIS scores
                    if log == True:
                        d = np.log1p(d)
                        fc['value'] = np.log1p(fc['value'])
                    acc = compute_WIS(fc, d)
                    acc = acc.reset_index()
                    acc['log_transform'] = log
                    acc['location'] = loc
                    acc['season'] = season
                    acc['phi'] = phi
                    acc['omega'] = omega
                    acc['w_sd_hyper'] = w_sd_hyper
                    acc['sigma_grw'] = sigma_grw
                    # append the AE
                    fc = fc[fc['output_type_id'] == 0.50]
                    fc = fc.merge(d.rename("obs"), left_on="target_end_date", right_index=True, how='left')
                    acc['MAE'] = np.abs((fc['value'] - fc['obs']).values)
                    log_collect.append(acc)

                loc_acc_collect.append(pd.concat(log_collect, axis=0))
            sf_acc_collect.append(pd.concat(loc_acc_collect, axis=0))
    return pd.concat(sf_acc_collect, axis=0)


# Worker state is initialized once per process rather than sent with every task.
_WORKER_DATA = None
_WORKER_SIM_PATH = None
_WORKER_SEASON = None
_WORKER_EVAL_START_DATE = None
_WORKER_EVAL_END_DATE = None


def _init_worker(data, worker_sim_path, worker_season, worker_eval_start_date, worker_eval_end_date):
    global _WORKER_DATA, _WORKER_SIM_PATH, _WORKER_SEASON
    global _WORKER_EVAL_START_DATE, _WORKER_EVAL_END_DATE
    _WORKER_DATA = data
    _WORKER_SIM_PATH = worker_sim_path
    _WORKER_SEASON = worker_season
    _WORKER_EVAL_START_DATE = worker_eval_start_date
    _WORKER_EVAL_END_DATE = worker_eval_end_date


def _compute_training_accuracy_worker(training_name):
    return compute_training_accuracy(
        training_name,
        _WORKER_DATA,
        _WORKER_SIM_PATH,
        _WORKER_SEASON,
        _WORKER_EVAL_START_DATE,
        _WORKER_EVAL_END_DATE,
    )


def get_worker_count(n_tasks):
    """Return the configured worker count, capped to the number of tasks."""
    configured_workers = os.environ.get('ACCURACY_WORKERS')
    if configured_workers is not None:
        workers = int(configured_workers)
    elif os.environ.get('SLURM_CPUS_PER_TASK') is not None:
        workers = int(os.environ['SLURM_CPUS_PER_TASK'])
    else:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError('ACCURACY_WORKERS must be at least 1')
    return min(workers, max(1, n_tasks))


def write_accuracy_outputs(training_acc, data):
    """Write observed score rows and summaries without expanding the raw score grid."""
    # omit horizon -1
    training_acc = training_acc[training_acc['horizon'] != -1]

    index_columns = ["log_transform", "season", "phi", "omega", "w_sd_hyper", "sigma_grw", "reference_date", "location", "horizon"]
    group_columns = ['log_transform', 'phi', 'omega', 'w_sd_hyper', 'sigma_grw']

    # Retain the small summary key domain, including groups whose scores are all NaN.
    summary_index = pd.MultiIndex.from_product(
        [
            [False, True],
            training_acc['phi'].unique(),
            training_acc['omega'].unique(),
            training_acc['w_sd_hyper'].unique(),
            training_acc['sigma_grw'].unique(),
        ],
        names=group_columns,
    ).sort_values()

    # Retain the location domain used by the previous maximalist index.
    training_acc = training_acc[
        training_acc['location'].isin(data['location'].unique())
    ]

    # Keep only observed combinations, in deterministic computation order.
    df = training_acc.set_index(index_columns)[['WIS', 'MAE']]
    # The previous maximalist frame stored metrics as object. Retaining that
    # dtype preserves its floating-point accumulation behavior in groupby.mean.
    df = df.astype({'WIS': object, 'MAE': object})

    # summary to csv
    df.groupby(by=group_columns)['WIS'].mean().reindex(summary_index).to_csv('accuracy_summary_WIS.csv')
    df.groupby(by=group_columns)['MAE'].mean().reindex(summary_index).to_csv('accuracy_summary_MAE.csv')

    # raw output to a .csv; unobserved Cartesian combinations are not written.
    df.to_csv('accuracy.csv')


def main():
    # list the trainings
    training_names = get_subfolders(sim_path)

    # retrieve the target data
    data = load_data(data_path, eval_start_date)

    # WIS computation loop; each training run is independent and can run in a separate process.
    n_workers = get_worker_count(len(training_names))
    print(f'Starting loop with {n_workers} worker(s)...', flush=True)
    training_acc_collect = [None] * len(training_names)

    # Update the bar only in the main process, as each training run completes.
    with tqdm(total=len(training_names), desc='Computing accuracy', unit='training') as progress:
        if n_workers == 1:
            for i, training_name in enumerate(training_names):
                training_acc_collect[i] = compute_training_accuracy(
                    training_name, data, sim_path, season, eval_start_date, eval_end_date
                )
                progress.update(1)
        else:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(data, sim_path, season, eval_start_date, eval_end_date),
            ) as executor:
                future_to_index = {
                    executor.submit(_compute_training_accuracy_worker, training_name): i
                    for i, training_name in enumerate(training_names)
                }
                for future in as_completed(future_to_index):
                    i = future_to_index[future]
                    # Store by input index, not completion order, to keep output deterministic.
                    training_acc_collect[i] = future.result()
                    progress.update(1)

    training_acc = pd.concat(training_acc_collect, axis=0)
    write_accuracy_outputs(training_acc, data)


if __name__ == '__main__':
    main()
