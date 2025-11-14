"""
Visualization utilities for cascade causal analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def plot_cascade_effects_heatmap(
    model,
    treatment_groups: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (12, 8),
    cmap: str = 'RdYlGn_r'
):
    """
    Plot a heatmap of treatment effects across layers and outcomes.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    treatment_groups : Optional[List[str]]
        Specific treatment groups to plot

    figsize : Tuple[int, int]
        Figure size

    cmap : str
        Colormap name
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.error("matplotlib and seaborn required for plotting")
        return

    if not model.is_fitted_:
        raise RuntimeError("Model must be fitted first")

    # Get ATE summary
    ate_df = model.get_ate_summary()

    if treatment_groups:
        ate_df = ate_df[ate_df['treatment_group'].isin(treatment_groups)]

    # Pivot for heatmap
    pivot_data = ate_df.pivot_table(
        index='outcome',
        columns='treatment_group',
        values='ate',
        aggfunc='first'
    )

    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot_data,
        annot=True,
        fmt='.3f',
        cmap=cmap,
        center=0,
        cbar_kws={'label': 'Average Treatment Effect'},
        ax=ax
    )

    ax.set_title('Treatment Effects Across Layers', fontsize=14, fontweight='bold')
    ax.set_xlabel('Treatment Group', fontsize=12)
    ax.set_ylabel('Outcome Variable', fontsize=12)

    plt.tight_layout()
    plt.show()


def plot_layer_comparison(
    model,
    layer_names: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (14, 6)
):
    """
    Compare treatment effects across different layers.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    layer_names : Optional[List[str]]
        Specific layers to compare

    figsize : Tuple[int, int]
        Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error("matplotlib required for plotting")
        return

    if not model.is_fitted_:
        raise RuntimeError("Model must be fitted first")

    ate_df = model.get_ate_summary()

    if layer_names:
        ate_df = ate_df[ate_df['layer'].isin(layer_names)]

    # Create subplots for each layer
    layers = ate_df['layer'].unique()
    n_layers = len(layers)

    fig, axes = plt.subplots(1, n_layers, figsize=figsize, sharey=False)
    if n_layers == 1:
        axes = [axes]

    for idx, layer in enumerate(layers):
        ax = axes[idx]
        layer_data = ate_df[ate_df['layer'] == layer]

        # Group by outcome
        for outcome in layer_data['outcome'].unique():
            outcome_data = layer_data[layer_data['outcome'] == outcome]

            x = range(len(outcome_data))
            y = outcome_data['ate'].values
            y_err_lower = outcome_data['ate_lower'].values if 'ate_lower' in outcome_data else None
            y_err_upper = outcome_data['ate_upper'].values if 'ate_upper' in outcome_data else None

            ax.plot(x, y, marker='o', label=outcome, linewidth=2)

            # Add confidence intervals if available
            if y_err_lower is not None and y_err_upper is not None:
                ax.fill_between(x, y_err_lower, y_err_upper, alpha=0.2)

        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_title(f'Layer: {layer}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Treatment Group Index', fontsize=10)
        ax.set_ylabel('Average Treatment Effect', fontsize=10)
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_treatment_effects_distribution(
    model,
    X: pd.DataFrame,
    outcome_var: str,
    layer_name: str,
    treatment_group: Optional[str] = None,
    bins: int = 30,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot distribution of individual treatment effects.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    X : pd.DataFrame
        Covariate matrix for prediction

    outcome_var : str
        Outcome variable to plot

    layer_name : str
        Layer name

    treatment_group : Optional[str]
        Specific treatment group (if multiple treatments)

    bins : int
        Number of histogram bins

    figsize : Tuple[int, int]
        Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error("matplotlib required for plotting")
        return

    if not model.is_fitted_:
        raise RuntimeError("Model must be fitted first")

    # Get predictions
    effects = model.predict_cascade_effects(X, layer_name=layer_name)

    if layer_name not in effects:
        raise ValueError(f"Layer '{layer_name}' not found in predictions")

    layer_effects = effects[layer_name]

    if outcome_var not in layer_effects:
        raise ValueError(f"Outcome '{outcome_var}' not found in layer '{layer_name}'")

    te = layer_effects[outcome_var]

    # Handle multiple treatments
    if len(te.shape) > 1:
        if treatment_group:
            tg_idx = model.treatment_groups.index(treatment_group)
            te = te[:, tg_idx]
        else:
            # Use first treatment
            te = te[:, 0]
            treatment_group = model.treatment_groups[0]

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(te, bins=bins, alpha=0.7, edgecolor='black', density=True)
    ax.axvline(x=np.mean(te), color='red', linestyle='--', linewidth=2,
              label=f'Mean: {np.mean(te):.3f}')
    ax.axvline(x=np.median(te), color='blue', linestyle='--', linewidth=2,
              label=f'Median: {np.median(te):.3f}')
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.5)

    title = f'Distribution of Treatment Effects\n{layer_name} - {outcome_var}'
    if treatment_group:
        title += f' (Treatment: {treatment_group})'

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Individual Treatment Effect', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_cost_savings_analysis(
    model,
    X: pd.DataFrame,
    baseline_treatment: str = 'control',
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot cost savings analysis for Kubernetes cascade model.

    Parameters
    ----------
    model : KubernetesCascadeModel
        Fitted Kubernetes cascade model

    X : pd.DataFrame
        Covariate matrix

    baseline_treatment : str
        Baseline treatment

    figsize : Tuple[int, int]
        Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error("matplotlib required for plotting")
        return

    if not hasattr(model, 'estimate_cost_savings'):
        logger.error("Model must be a KubernetesCascadeModel")
        return

    savings_df = model.estimate_cost_savings(X, baseline_treatment)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: Mean cost effect
    ax1.barh(savings_df['treatment'], savings_df['mean_cost_effect'])
    ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Mean Cost Effect', fontsize=12)
    ax1.set_ylabel('Treatment', fontsize=12)
    ax1.set_title('Mean Cost Effect by Treatment', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x')

    # Plot 2: Total cost effect
    colors = ['green' if x > 0 else 'red' for x in savings_df['total_cost_effect']]
    ax2.barh(savings_df['treatment'], savings_df['total_cost_effect'], color=colors, alpha=0.7)
    ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Total Cost Effect', fontsize=12)
    ax2.set_title('Total Cost Effect by Treatment', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.show()

    return savings_df


def create_cascade_report(
    model,
    X: pd.DataFrame,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Create a comprehensive cascade analysis report.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    X : pd.DataFrame
        Covariate matrix for prediction

    output_path : Optional[str]
        Path to save report (CSV format)

    Returns
    -------
    report : pd.DataFrame
        Comprehensive report
    """
    if not model.is_fitted_:
        raise RuntimeError("Model must be fitted first")

    # Get ATE summary
    ate_summary = model.get_ate_summary()

    # Get predictions for heterogeneity analysis
    effects = model.predict_cascade_effects(X)

    # Add heterogeneity metrics
    heterogeneity = []
    for layer_name, layer_effects in effects.items():
        for outcome_var, te in layer_effects.items():
            for i, treatment_group in enumerate(model.treatment_groups):
                te_i = te[:, i] if len(te.shape) > 1 else te

                heterogeneity.append({
                    'layer': layer_name,
                    'outcome': outcome_var,
                    'treatment_group': treatment_group,
                    'te_std': np.std(te_i),
                    'te_min': np.min(te_i),
                    'te_max': np.max(te_i),
                    'te_q25': np.percentile(te_i, 25),
                    'te_q75': np.percentile(te_i, 75),
                })

    heterogeneity_df = pd.DataFrame(heterogeneity)

    # Merge with ATE summary
    report = ate_summary.merge(
        heterogeneity_df,
        on=['layer', 'outcome', 'treatment_group'],
        how='left'
    )

    # Add metadata
    report['n_layers'] = len(model.layers)
    report['n_samples'] = len(X)

    if output_path:
        report.to_csv(output_path, index=False)
        logger.info(f"Report saved to {output_path}")

    return report
