"""Helpers for rmantis2: Mantis2.predict() with a real-calendar start week.

Mirrors mantis.v2.inference.Mantis2.predict, but lets the caller set the
ISO week of the first observation instead of always using ISO week 1.
"""
from datetime import date, timedelta

import numpy as np
import torch


@torch.inference_mode()
def predict_with_start(model, time_series, start_iso_week=1):
    history = np.asarray(time_series, dtype=np.float32)
    if history.ndim == 1:
        history = history[None, :]
    n_targets, n_weeks = history.shape
    if not 1 <= n_targets <= 6 or n_weeks < 8:
        raise ValueError("Provide 1 to 6 targets with at least 8 weeks of history.")

    ctx, horizon = model.context_length, model.prediction_length
    start = max(0, n_weeks - ctx)
    history_weeks = n_weeks - start
    # 2000-01-03 is ISO week 1 of a 52-week ISO year.
    first_week = date(2000, 1, 3) + timedelta(weeks=int(start_iso_week) - 1)
    iso_weeks = np.array([
        (first_week + timedelta(weeks=offset)).isocalendar()[1]
        for offset in range(start, n_weeks + horizon)
    ])
    angle = 2 * np.pi * iso_weeks / 52.18
    calendar = np.stack([np.sin(angle), np.cos(angle)]).astype(np.float32)

    history = history[:, start:]
    targets = np.arcsinh(np.where(history < 0, np.nan, history))
    context = np.concatenate([targets, calendar[:, :history_weeks]], axis=0)
    future = np.concatenate(
        [np.full((n_targets, horizon), np.nan, dtype=np.float32),
         calendar[:, history_weeks:]],
        axis=0,
    )
    dev = model.device
    out = model.model(
        context=torch.from_numpy(context).to(dev),
        future_covariates=torch.from_numpy(future).to(dev),
        group_ids=torch.zeros(n_targets + 2, dtype=torch.long, device=dev),
        num_output_patches=1,
    )
    return torch.sinh(out.quantile_preds[:n_targets]).float().cpu().numpy()
