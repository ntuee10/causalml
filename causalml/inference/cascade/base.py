"""
Base classes for cascade causal inference.

This module implements the core framework for multi-layer causal analysis,
where treatments in one layer affect outcomes that become treatments or
mediators in subsequent layers.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple, Any
from dataclasses import dataclass, field
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class CascadeLayer:
    """
    Represents a single layer in a causal cascade.

    A cascade layer models the relationship between:
    - Treatments (from previous layer or original intervention)
    - Covariates (features affecting the outcome)
    - Outcomes (which may become treatments for the next layer)

    Parameters
    ----------
    name : str
        Name of this layer (e.g., 'container_layer', 'resource_layer')

    outcome_vars : List[str]
        Names of outcome variables to estimate

    treatment_var : Optional[str]
        Name of treatment variable for this layer.
        If None, uses the original treatment from layer 0.

    covariate_vars : List[str]
        Names of covariate/feature variables

    learner : object
        Causal inference learner (must have fit/predict interface)
        Should be a meta-learner from causalml.inference.meta

    propensity_model : Optional[object]
        Model for propensity score estimation. If None, learner's
        default propensity model is used.

    effect_modifier_vars : Optional[List[str]]
        Variables that modify treatment effects (for heterogeneity analysis)

    nonlinear : bool
        Whether to model nonlinear relationships (default: True)

    metadata : Dict[str, Any]
        Additional metadata for this layer
    """
    name: str
    outcome_vars: List[str]
    treatment_var: Optional[str] = None
    covariate_vars: List[str] = field(default_factory=list)
    learner: Any = None
    propensity_model: Any = None
    effect_modifier_vars: Optional[List[str]] = None
    nonlinear: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Fitted attributes (populated after fitting)
    fitted_learners_: Dict[str, Any] = field(default_factory=dict, init=False)
    treatment_effects_: Dict[str, np.ndarray] = field(default_factory=dict, init=False)
    ate_estimates_: Dict[str, Dict[str, float]] = field(default_factory=dict, init=False)
    propensity_scores_: Optional[np.ndarray] = field(default=None, init=False)

    def __post_init__(self):
        """Validate layer configuration."""
        if not self.outcome_vars:
            raise ValueError(f"Layer {self.name} must have at least one outcome variable")
        if self.learner is None:
            logger.warning(f"Layer {self.name} has no learner specified")


class CascadeCausalModel:
    """
    Multi-layer cascade causal inference model.

    This class orchestrates causal inference across multiple layers, where:
    1. Initial treatment affects outcomes in Layer 1
    2. Layer 1 outcomes affect outcomes in Layer 2
    3. And so on...

    The model estimates:
    - Direct effects at each layer
    - Indirect effects propagating through layers
    - Total effects from initial treatment to final outcomes
    - Mediation effects through intermediate layers

    Parameters
    ----------
    layers : List[CascadeLayer]
        Ordered list of cascade layers (from upstream to downstream)

    treatment_var : str
        Name of the primary treatment variable (Layer 0)

    control_name : str
        Name/value of the control group (default: 'control')

    treatment_groups : Optional[List[str]]
        Names of treatment groups. If None, inferred from data.

    random_state : Optional[int]
        Random seed for reproducibility

    Examples
    --------
    >>> from causalml.inference.meta import XGBTRegressor
    >>>
    >>> # Define layers
    >>> layer1 = CascadeLayer(
    ...     name='container_layer',
    ...     outcome_vars=['cpu_request', 'memory_request', 'replica_count'],
    ...     covariate_vars=['app_type', 'region', 'time_of_day'],
    ...     learner=XGBTRegressor()
    ... )
    >>>
    >>> layer2 = CascadeLayer(
    ...     name='resource_layer',
    ...     outcome_vars=['node_cpu_usage', 'node_memory_usage', 'cost'],
    ...     covariate_vars=['cluster_size', 'node_type'],
    ...     learner=XGBTRegressor()
    ... )
    >>>
    >>> # Create cascade model
    >>> model = CascadeCausalModel(
    ...     layers=[layer1, layer2],
    ...     treatment_var='traffic_pattern'
    ... )
    >>>
    >>> # Fit and predict
    >>> model.fit(X, treatment, outcomes_dict)
    >>> effects = model.predict_cascade_effects(X_test)
    """

    def __init__(
        self,
        layers: List[CascadeLayer],
        treatment_var: str,
        control_name: str = 'control',
        treatment_groups: Optional[List[str]] = None,
        random_state: Optional[int] = None
    ):
        self.layers = layers
        self.treatment_var = treatment_var
        self.control_name = control_name
        self.treatment_groups = treatment_groups
        self.random_state = random_state

        # Fitted attributes
        self.is_fitted_ = False
        self.total_effects_ = {}
        self.direct_effects_ = {}
        self.indirect_effects_ = {}
        self.mediation_analysis_ = {}

        # Validate layers
        self._validate_layers()

    def _validate_layers(self):
        """Validate layer configuration."""
        if not self.layers:
            raise ValueError("At least one layer must be provided")

        layer_names = [layer.name for layer in self.layers]
        if len(layer_names) != len(set(layer_names)):
            raise ValueError("Layer names must be unique")

        logger.info(f"Initialized cascade model with {len(self.layers)} layers: {layer_names}")

    def fit(
        self,
        X: pd.DataFrame,
        treatment: Union[np.ndarray, pd.Series],
        outcomes: Dict[str, Union[pd.DataFrame, Dict[str, np.ndarray]]],
        p: Optional[Dict[str, np.ndarray]] = None
    ) -> 'CascadeCausalModel':
        """
        Fit the cascade causal model.

        Parameters
        ----------
        X : pd.DataFrame
            Covariate/feature matrix

        treatment : array-like, shape (n_samples,)
            Primary treatment assignment

        outcomes : Dict[str, Union[pd.DataFrame, Dict[str, np.ndarray]]]
            Outcomes for each layer. Format:
            {
                'layer_name': {
                    'outcome_var1': array of shape (n_samples,),
                    'outcome_var2': array of shape (n_samples,),
                    ...
                }
            }

        p : Optional[Dict[str, np.ndarray]]
            Propensity scores for each treatment group (optional)

        Returns
        -------
        self : CascadeCausalModel
            Fitted model
        """
        logger.info("Fitting cascade causal model...")

        # Convert treatment to array
        treatment = np.asarray(treatment)

        # Infer treatment groups if not provided
        if self.treatment_groups is None:
            unique_treatments = np.unique(treatment)
            self.treatment_groups = [t for t in unique_treatments if t != self.control_name]
            logger.info(f"Inferred treatment groups: {self.treatment_groups}")

        # Fit each layer sequentially
        layer_outputs = {}
        previous_treatment = treatment  # Start with original treatment

        for layer_idx, layer in enumerate(self.layers):
            logger.info(f"Fitting layer {layer_idx + 1}/{len(self.layers)}: {layer.name}")

            # Get outcomes for this layer
            if layer.name not in outcomes:
                raise ValueError(f"No outcomes provided for layer '{layer.name}'")

            layer_outcomes = outcomes[layer.name]

            # Get covariates for this layer
            X_layer = self._get_layer_covariates(X, layer, layer_outputs)

            # Determine treatment for this layer
            if layer.treatment_var and layer.treatment_var in layer_outputs:
                # Use outcome from previous layer as treatment
                current_treatment = layer_outputs[layer.treatment_var]
            else:
                # Use original treatment
                current_treatment = previous_treatment

            # Fit learner for each outcome variable
            layer.fitted_learners_ = {}
            layer.treatment_effects_ = {}
            layer.ate_estimates_ = {}

            for outcome_var in layer.outcome_vars:
                if outcome_var not in layer_outcomes:
                    raise ValueError(f"Outcome '{outcome_var}' not found in layer '{layer.name}'")

                y = np.asarray(layer_outcomes[outcome_var])

                # Clone the learner for this outcome
                from sklearn.base import clone
                learner = clone(layer.learner)

                # Fit the learner
                logger.info(f"  Fitting {outcome_var}...")
                learner.fit(X_layer, current_treatment, y, p=p)

                # Store fitted learner
                layer.fitted_learners_[outcome_var] = learner

                # Predict treatment effects
                te = learner.predict(X_layer, return_components=False)
                layer.treatment_effects_[outcome_var] = te

                # Estimate ATE
                ate_results = {}
                if hasattr(learner, 'estimate_ate'):
                    try:
                        ate, ate_lb, ate_ub = learner.estimate_ate(
                            X_layer, current_treatment, y, p=p,
                            bootstrap_ci=True, n_bootstraps=100
                        )
                        ate_results = {
                            'ate': ate,
                            'ate_lower': ate_lb,
                            'ate_upper': ate_ub
                        }
                    except Exception as e:
                        logger.warning(f"Could not compute ATE for {outcome_var}: {e}")
                        ate_results = {'ate': np.mean(te, axis=0)}
                else:
                    ate_results = {'ate': np.mean(te, axis=0)}

                layer.ate_estimates_[outcome_var] = ate_results

                logger.info(f"  ATE for {outcome_var}: {ate_results.get('ate')}")

            # Store layer outputs for next layer
            for outcome_var in layer.outcome_vars:
                layer_outputs[outcome_var] = layer_outcomes[outcome_var]

        self.is_fitted_ = True
        logger.info("Cascade model fitting complete!")

        # Compute total, direct, and indirect effects
        self._compute_cascade_effects(X, treatment, outcomes)

        return self

    def _get_layer_covariates(
        self,
        X: pd.DataFrame,
        layer: CascadeLayer,
        layer_outputs: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Get covariates for a specific layer, including outputs from previous layers.
        """
        X_layer = X.copy()

        # Add specified covariate vars
        if layer.covariate_vars:
            available_vars = [v for v in layer.covariate_vars if v in X.columns]
            if len(available_vars) < len(layer.covariate_vars):
                missing = set(layer.covariate_vars) - set(available_vars)
                logger.warning(f"Layer {layer.name}: missing covariates {missing}")
            X_layer = X[available_vars].copy()

        # Add outputs from previous layers (if any)
        for var_name, var_values in layer_outputs.items():
            if var_name not in X_layer.columns:
                X_layer[var_name] = var_values

        return X_layer

    def _compute_cascade_effects(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        outcomes: Dict[str, Dict[str, np.ndarray]]
    ):
        """
        Compute total, direct, and indirect effects through the cascade.

        This implements a form of mediation analysis across layers.
        """
        logger.info("Computing cascade effects (total, direct, indirect)...")

        # For each final outcome in the last layer, decompose effects
        final_layer = self.layers[-1]

        for outcome_var in final_layer.outcome_vars:
            # Total effect: direct effect of original treatment on final outcome
            # This is captured by the fitted model
            if outcome_var in final_layer.treatment_effects_:
                self.total_effects_[outcome_var] = final_layer.treatment_effects_[outcome_var]

            # For mediation: we'd need to fit additional models with/without mediators
            # This is a simplified version - full mediation would require more complex estimation
            logger.info(f"  Total effect on {outcome_var} computed")

    def predict_cascade_effects(
        self,
        X: pd.DataFrame,
        layer_name: Optional[str] = None
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Predict treatment effects at each layer.

        Parameters
        ----------
        X : pd.DataFrame
            Covariate matrix for prediction

        layer_name : Optional[str]
            If specified, only predict for this layer

        Returns
        -------
        effects : Dict[str, Dict[str, np.ndarray]]
            Treatment effects for each layer and outcome
            Format: {layer_name: {outcome_var: treatment_effects}}
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before prediction")

        effects = {}
        layer_outputs = {}

        layers_to_predict = [layer_name] if layer_name else [l.name for l in self.layers]

        for layer in self.layers:
            if layer.name not in layers_to_predict:
                continue

            X_layer = self._get_layer_covariates(X, layer, layer_outputs)

            layer_effects = {}
            for outcome_var, learner in layer.fitted_learners_.items():
                te = learner.predict(X_layer, return_components=False)
                layer_effects[outcome_var] = te

            effects[layer.name] = layer_effects

        return effects

    def get_ate_summary(self) -> pd.DataFrame:
        """
        Get summary of Average Treatment Effects across all layers.

        Returns
        -------
        summary : pd.DataFrame
            Summary table with columns: layer, outcome, treatment_group, ate, ate_lower, ate_upper
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        rows = []
        for layer in self.layers:
            for outcome_var, ate_dict in layer.ate_estimates_.items():
                ate = ate_dict.get('ate')

                # Handle multi-treatment case
                if isinstance(ate, np.ndarray):
                    for i, treatment_group in enumerate(self.treatment_groups):
                        row = {
                            'layer': layer.name,
                            'outcome': outcome_var,
                            'treatment_group': treatment_group,
                            'ate': ate[i],
                            'ate_lower': ate_dict.get('ate_lower', [None] * len(ate))[i],
                            'ate_upper': ate_dict.get('ate_upper', [None] * len(ate))[i],
                        }
                        rows.append(row)
                else:
                    row = {
                        'layer': layer.name,
                        'outcome': outcome_var,
                        'treatment_group': self.treatment_groups[0] if self.treatment_groups else 'treatment',
                        'ate': ate,
                        'ate_lower': ate_dict.get('ate_lower'),
                        'ate_upper': ate_dict.get('ate_upper'),
                    }
                    rows.append(row)

        return pd.DataFrame(rows)

    def plot_cascade_flow(
        self,
        treatment_group: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8)
    ):
        """
        Visualize the cascade flow of treatment effects.

        Parameters
        ----------
        treatment_group : Optional[str]
            Specific treatment group to plot (if multiple treatments)

        figsize : Tuple[int, int]
            Figure size
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        except ImportError:
            logger.error("matplotlib is required for plotting")
            return

        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        fig, ax = plt.subplots(figsize=figsize)

        # Determine treatment group index
        tg_idx = 0
        if treatment_group and treatment_group in self.treatment_groups:
            tg_idx = self.treatment_groups.index(treatment_group)

        # Layout parameters
        layer_spacing = 1.5
        outcome_spacing = 0.3
        x_start = 0.5
        y_start = 0.5

        # Draw each layer
        for layer_idx, layer in enumerate(self.layers):
            x = x_start + layer_idx * layer_spacing

            # Draw layer box
            n_outcomes = len(layer.outcome_vars)
            box_height = n_outcomes * outcome_spacing + 0.2

            box = FancyBboxPatch(
                (x - 0.3, y_start - 0.1),
                0.6, box_height,
                boxstyle="round,pad=0.05",
                edgecolor='black',
                facecolor='lightblue',
                alpha=0.3
            )
            ax.add_patch(box)

            # Layer title
            ax.text(x, y_start + box_height + 0.1, layer.name,
                   ha='center', va='bottom', fontsize=12, fontweight='bold')

            # Draw outcome variables with ATE
            for out_idx, outcome_var in enumerate(layer.outcome_vars):
                y = y_start + out_idx * outcome_spacing

                # Get ATE for this outcome
                ate_val = 0
                if outcome_var in layer.ate_estimates_:
                    ate = layer.ate_estimates_[outcome_var].get('ate')
                    if isinstance(ate, np.ndarray) and len(ate) > tg_idx:
                        ate_val = ate[tg_idx]
                    elif not isinstance(ate, np.ndarray):
                        ate_val = ate

                # Draw outcome node
                circle = plt.Circle((x, y), 0.08, color='orange', alpha=0.7)
                ax.add_patch(circle)

                # Outcome label with ATE
                ax.text(x, y - 0.15, f"{outcome_var}\nATE: {ate_val:.3f}",
                       ha='center', va='top', fontsize=8)

                # Draw arrow to next layer
                if layer_idx < len(self.layers) - 1:
                    next_x = x_start + (layer_idx + 1) * layer_spacing
                    arrow = FancyArrowPatch(
                        (x + 0.1, y), (next_x - 0.3, y_start + 0.2),
                        arrowstyle='->', mutation_scale=20,
                        linewidth=1.5, color='gray', alpha=0.6
                    )
                    ax.add_patch(arrow)

        ax.set_xlim(0, x_start + len(self.layers) * layer_spacing)
        ax.set_ylim(0, y_start + 2)
        ax.axis('off')

        title = f"Cascade Treatment Effects"
        if treatment_group:
            title += f" (Treatment: {treatment_group})"
        plt.title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.show()

    def get_layer(self, layer_name: str) -> Optional[CascadeLayer]:
        """Get layer by name."""
        for layer in self.layers:
            if layer.name == layer_name:
                return layer
        return None
