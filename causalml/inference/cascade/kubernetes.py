"""
Kubernetes-specific cascade causal inference implementation.

This module provides tools for analyzing causal relationships in Kubernetes
environments across three layers:
1. User Application Layer: Application configurations and traffic patterns
2. Container Layer: Container resource requests, replicas, and pod metrics
3. Resource Layer: Node-level resource utilization and costs
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple
import logging
from dataclasses import dataclass

from .base import CascadeLayer, CascadeCausalModel

logger = logging.getLogger(__name__)


class KubernetesDataGenerator:
    """
    Generate synthetic Kubernetes metrics data for cascade causal analysis.

    This generates realistic multi-layer data simulating:
    - Application variations (treatments)
    - Container-level metrics (intermediate outcomes)
    - Resource-level metrics (final outcomes)

    Parameters
    ----------
    n_samples : int
        Number of samples to generate

    treatment_configs : Dict[str, Dict]
        Configuration for each treatment group with causal effects

    random_state : Optional[int]
        Random seed for reproducibility

    noise_level : float
        Amount of noise to add (0 = no noise, 1 = high noise)

    nonlinear : bool
        Whether to include nonlinear relationships

    Examples
    --------
    >>> generator = KubernetesDataGenerator(n_samples=1000, random_state=42)
    >>> data = generator.generate()
    >>> X, treatment, outcomes = data['X'], data['treatment'], data['outcomes']
    """

    def __init__(
        self,
        n_samples: int = 1000,
        treatment_configs: Optional[Dict[str, Dict]] = None,
        random_state: Optional[int] = None,
        noise_level: float = 0.1,
        nonlinear: bool = True
    ):
        self.n_samples = n_samples
        self.treatment_configs = treatment_configs or self._default_treatment_configs()
        self.random_state = random_state
        self.noise_level = noise_level
        self.nonlinear = nonlinear

        if random_state is not None:
            np.random.seed(random_state)

    def _default_treatment_configs(self) -> Dict[str, Dict]:
        """Default treatment configurations for Kubernetes workloads."""
        return {
            'control': {
                'description': 'Baseline traffic pattern',
                'container_cpu_effect': 0.0,
                'container_memory_effect': 0.0,
                'replica_effect': 0.0,
                'resource_cpu_effect': 0.0,
                'resource_memory_effect': 0.0,
                'cost_effect': 0.0,
            },
            'high_traffic': {
                'description': 'High traffic load pattern',
                'container_cpu_effect': 0.5,
                'container_memory_effect': 0.3,
                'replica_effect': 0.8,
                'resource_cpu_effect': 0.6,
                'resource_memory_effect': 0.4,
                'cost_effect': 0.7,
            },
            'bursty_traffic': {
                'description': 'Bursty/spiky traffic pattern',
                'container_cpu_effect': 0.4,
                'container_memory_effect': 0.2,
                'replica_effect': 0.6,
                'resource_cpu_effect': 0.5,
                'resource_memory_effect': 0.3,
                'cost_effect': 0.55,
            },
            'feature_enabled': {
                'description': 'New feature flag enabled',
                'container_cpu_effect': 0.3,
                'container_memory_effect': 0.5,
                'replica_effect': 0.2,
                'resource_cpu_effect': 0.35,
                'resource_memory_effect': 0.45,
                'cost_effect': 0.4,
            },
        }

    def generate(self) -> Dict[str, Union[pd.DataFrame, np.ndarray, Dict]]:
        """
        Generate synthetic Kubernetes cascade data.

        Returns
        -------
        data : Dict
            Dictionary containing:
            - 'X': DataFrame of covariates
            - 'treatment': array of treatment assignments
            - 'outcomes': Dict with outcomes for each layer
            - 'true_effects': Dict with ground truth treatment effects
        """
        logger.info(f"Generating {self.n_samples} samples of Kubernetes data...")

        # Generate base covariates
        X = self._generate_covariates()

        # Assign treatments
        treatment = self._assign_treatments(X)

        # Generate outcomes for each layer
        outcomes = {}
        true_effects = {}

        # Layer 1: Container metrics
        container_outcomes, container_effects = self._generate_container_outcomes(X, treatment)
        outcomes['container_layer'] = container_outcomes
        true_effects['container_layer'] = container_effects

        # Layer 2: Resource metrics (depends on container outcomes)
        resource_outcomes, resource_effects = self._generate_resource_outcomes(
            X, treatment, container_outcomes
        )
        outcomes['resource_layer'] = resource_outcomes
        true_effects['resource_layer'] = resource_effects

        logger.info("Data generation complete!")

        return {
            'X': X,
            'treatment': treatment,
            'outcomes': outcomes,
            'true_effects': true_effects,
        }

    def _generate_covariates(self) -> pd.DataFrame:
        """Generate covariate features."""
        n = self.n_samples

        # Application-level covariates
        app_types = np.random.choice(['web', 'api', 'worker', 'batch'], size=n)
        regions = np.random.choice(['us-east', 'us-west', 'eu-west', 'ap-south'], size=n)
        time_of_day = np.random.choice(['morning', 'afternoon', 'evening', 'night'], size=n)

        # Cluster-level covariates
        cluster_size = np.random.choice(['small', 'medium', 'large'], size=n)
        node_type = np.random.choice(['cpu-optimized', 'memory-optimized', 'balanced'], size=n)

        # Numerical features
        baseline_requests = np.random.exponential(scale=100, size=n)
        baseline_latency = np.random.gamma(shape=2, scale=50, size=n)

        # Convert categoricals to numeric for modeling
        X = pd.DataFrame({
            'app_type': app_types,
            'region': regions,
            'time_of_day': time_of_day,
            'cluster_size': cluster_size,
            'node_type': node_type,
            'baseline_requests': baseline_requests,
            'baseline_latency': baseline_latency,
        })

        # One-hot encode categorical variables
        X_encoded = pd.get_dummies(X, columns=[
            'app_type', 'region', 'time_of_day', 'cluster_size', 'node_type'
        ])

        return X_encoded

    def _assign_treatments(self, X: pd.DataFrame) -> np.ndarray:
        """Assign treatments with potential confounding."""
        n = len(X)
        treatment_names = list(self.treatment_configs.keys())

        # Simple random assignment (could add confounding based on X)
        treatment = np.random.choice(treatment_names, size=n)

        return treatment

    def _generate_container_outcomes(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Generate container-layer outcomes."""
        n = len(X)

        # Base values (without treatment)
        base_cpu_request = 0.5 + 0.3 * np.random.randn(n)
        base_memory_request = 1.0 + 0.5 * np.random.randn(n)
        base_replicas = 3 + 2 * np.random.randn(n)

        # Add confounding from covariates
        if 'baseline_requests' in X.columns:
            base_cpu_request += 0.002 * X['baseline_requests'].values
            base_memory_request += 0.001 * X['baseline_requests'].values
            base_replicas += 0.01 * X['baseline_requests'].values

        # Initialize outcomes
        cpu_request = base_cpu_request.copy()
        memory_request = base_memory_request.copy()
        replicas = base_replicas.copy()

        # Apply treatment effects
        treatment_effects_cpu = np.zeros(n)
        treatment_effects_memory = np.zeros(n)
        treatment_effects_replicas = np.zeros(n)

        for t_name, t_config in self.treatment_configs.items():
            mask = treatment == t_name

            # Linear effects
            cpu_effect = t_config['container_cpu_effect']
            memory_effect = t_config['container_memory_effect']
            replica_effect = t_config['replica_effect']

            # Nonlinear effects (quadratic and interaction terms)
            if self.nonlinear and 'baseline_requests' in X.columns:
                baseline_req = X['baseline_requests'].values[mask]
                # Quadratic effect: higher baseline amplifies treatment
                cpu_effect_nl = cpu_effect * (1 + 0.005 * baseline_req)
                memory_effect_nl = memory_effect * (1 + 0.003 * baseline_req)
                replica_effect_nl = replica_effect * (1 + 0.01 * baseline_req)
            else:
                cpu_effect_nl = cpu_effect
                memory_effect_nl = memory_effect
                replica_effect_nl = replica_effect

            cpu_request[mask] += cpu_effect_nl
            memory_request[mask] += memory_effect_nl
            replicas[mask] += replica_effect_nl

            treatment_effects_cpu[mask] = cpu_effect_nl
            treatment_effects_memory[mask] = memory_effect_nl
            treatment_effects_replicas[mask] = replica_effect_nl

        # Add noise
        cpu_request += self.noise_level * np.random.randn(n)
        memory_request += self.noise_level * np.random.randn(n)
        replicas += self.noise_level * np.random.randn(n)

        # Ensure positive values
        cpu_request = np.maximum(cpu_request, 0.1)
        memory_request = np.maximum(memory_request, 0.1)
        replicas = np.maximum(replicas, 1)

        outcomes = {
            'cpu_request': cpu_request,
            'memory_request': memory_request,
            'replica_count': replicas,
        }

        effects = {
            'cpu_request': treatment_effects_cpu,
            'memory_request': treatment_effects_memory,
            'replica_count': treatment_effects_replicas,
        }

        return outcomes, effects

    def _generate_resource_outcomes(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        container_outcomes: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Generate resource-layer outcomes (depends on container outcomes)."""
        n = len(X)

        # Base resource usage
        base_node_cpu = 40 + 10 * np.random.randn(n)
        base_node_memory = 60 + 15 * np.random.randn(n)
        base_cost = 100 + 30 * np.random.randn(n)

        # Resource usage depends on container metrics (CASCADE EFFECT)
        cpu_request = container_outcomes['cpu_request']
        memory_request = container_outcomes['memory_request']
        replicas = container_outcomes['replica_count']

        # Linear cascade effects
        node_cpu = base_node_cpu + 15 * cpu_request + 5 * replicas
        node_memory = base_node_memory + 20 * memory_request + 3 * replicas
        cost = base_cost + 10 * cpu_request + 8 * memory_request + 12 * replicas

        # Nonlinear cascade effects
        if self.nonlinear:
            # Interaction: high CPU + high replicas = superlinear cost
            node_cpu += 0.5 * cpu_request * replicas
            node_memory += 0.3 * memory_request * replicas
            cost += 0.8 * cpu_request * memory_request

        # Direct treatment effects (in addition to cascade)
        treatment_effects_node_cpu = np.zeros(n)
        treatment_effects_node_memory = np.zeros(n)
        treatment_effects_cost = np.zeros(n)

        for t_name, t_config in self.treatment_configs.items():
            mask = treatment == t_name

            # Direct effects (not mediated by container layer)
            direct_cpu_effect = t_config['resource_cpu_effect'] * 5
            direct_memory_effect = t_config['resource_memory_effect'] * 5
            direct_cost_effect = t_config['cost_effect'] * 10

            node_cpu[mask] += direct_cpu_effect
            node_memory[mask] += direct_memory_effect
            cost[mask] += direct_cost_effect

            treatment_effects_node_cpu[mask] = direct_cpu_effect
            treatment_effects_node_memory[mask] = direct_memory_effect
            treatment_effects_cost[mask] = direct_cost_effect

        # Add noise
        node_cpu += self.noise_level * 5 * np.random.randn(n)
        node_memory += self.noise_level * 8 * np.random.randn(n)
        cost += self.noise_level * 15 * np.random.randn(n)

        # Ensure positive values
        node_cpu = np.maximum(node_cpu, 0)
        node_memory = np.maximum(node_memory, 0)
        cost = np.maximum(cost, 0)

        outcomes = {
            'node_cpu_usage': node_cpu,
            'node_memory_usage': node_memory,
            'cost': cost,
        }

        effects = {
            'node_cpu_usage': treatment_effects_node_cpu,
            'node_memory_usage': treatment_effects_node_memory,
            'cost': treatment_effects_cost,
        }

        return outcomes, effects


class KubernetesCascadeModel(CascadeCausalModel):
    """
    Kubernetes-specific cascade causal model.

    This is a specialized version of CascadeCausalModel configured for
    Kubernetes environments with three layers:
    1. User Application Layer
    2. Container Layer
    3. Resource Layer

    Parameters
    ----------
    container_learner : object
        Learner for container-layer outcomes (default: XGBTRegressor)

    resource_learner : object
        Learner for resource-layer outcomes (default: XGBTRegressor)

    treatment_var : str
        Name of treatment variable (default: 'traffic_pattern')

    control_name : str
        Name of control group (default: 'control')

    treatment_groups : Optional[List[str]]
        List of treatment groups

    random_state : Optional[int]
        Random seed

    Examples
    --------
    >>> from causalml.inference.meta import XGBTRegressor
    >>> model = KubernetesCascadeModel(
    ...     container_learner=XGBTRegressor(),
    ...     resource_learner=XGBTRegressor()
    ... )
    >>> model.fit(X, treatment, outcomes)
    >>> effects = model.predict_cascade_effects(X_test)
    >>> summary = model.get_ate_summary()
    """

    def __init__(
        self,
        container_learner=None,
        resource_learner=None,
        treatment_var: str = 'traffic_pattern',
        control_name: str = 'control',
        treatment_groups: Optional[List[str]] = None,
        random_state: Optional[int] = None
    ):
        # Default to XGBoost if no learner specified
        if container_learner is None:
            try:
                from causalml.inference.meta import XGBTRegressor
                container_learner = XGBTRegressor(random_state=random_state)
            except ImportError:
                logger.warning("XGBoost not available, using base learner")
                container_learner = None

        if resource_learner is None:
            try:
                from causalml.inference.meta import XGBTRegressor
                resource_learner = XGBTRegressor(random_state=random_state)
            except ImportError:
                logger.warning("XGBoost not available, using base learner")
                resource_learner = None

        # Define Kubernetes-specific layers
        container_layer = CascadeLayer(
            name='container_layer',
            outcome_vars=['cpu_request', 'memory_request', 'replica_count'],
            treatment_var=None,  # Uses original treatment
            covariate_vars=[],   # Will use all available covariates
            learner=container_learner,
            nonlinear=True,
            metadata={
                'description': 'Container resource requests and scaling',
                'layer_type': 'intermediate'
            }
        )

        resource_layer = CascadeLayer(
            name='resource_layer',
            outcome_vars=['node_cpu_usage', 'node_memory_usage', 'cost'],
            treatment_var=None,  # Uses original treatment
            covariate_vars=[],   # Will use all available covariates + container outcomes
            learner=resource_learner,
            nonlinear=True,
            metadata={
                'description': 'Node-level resource utilization and cost',
                'layer_type': 'final'
            }
        )

        layers = [container_layer, resource_layer]

        super().__init__(
            layers=layers,
            treatment_var=treatment_var,
            control_name=control_name,
            treatment_groups=treatment_groups,
            random_state=random_state
        )

    def estimate_cost_savings(
        self,
        X: pd.DataFrame,
        baseline_treatment: str = 'control'
    ) -> pd.DataFrame:
        """
        Estimate potential cost savings from treatment optimization.

        Parameters
        ----------
        X : pd.DataFrame
            Covariate matrix

        baseline_treatment : str
            Baseline treatment to compare against

        Returns
        -------
        savings : pd.DataFrame
            Cost savings for each treatment vs baseline
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        effects = self.predict_cascade_effects(X)

        # Get cost effects from resource layer
        resource_effects = effects['resource_layer']

        if 'cost' not in resource_effects:
            raise ValueError("Model does not include 'cost' outcome")

        cost_effects = resource_effects['cost']

        # Compute savings for each treatment
        savings_data = []
        for i, treatment_group in enumerate(self.treatment_groups):
            if treatment_group == baseline_treatment:
                continue

            # Treatment effect on cost
            te = cost_effects[:, i]
            mean_effect = np.mean(te)
            total_effect = np.sum(te)

            savings_data.append({
                'treatment': treatment_group,
                'baseline': baseline_treatment,
                'mean_cost_effect': mean_effect,
                'total_cost_effect': total_effect,
                'potential_savings': -total_effect if mean_effect < 0 else 0,
            })

        return pd.DataFrame(savings_data)

    def analyze_bottlenecks(self) -> pd.DataFrame:
        """
        Analyze which layer contributes most to resource costs.

        Returns
        -------
        bottlenecks : pd.DataFrame
            Analysis of cost drivers by layer
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        results = []

        # Analyze each treatment group
        for treatment_group in self.treatment_groups:
            # Get effects at each layer
            container_layer = self.get_layer('container_layer')
            resource_layer = self.get_layer('resource_layer')

            # Container layer effects
            container_cost = 0
            for outcome_var in ['cpu_request', 'memory_request', 'replica_count']:
                if outcome_var in container_layer.ate_estimates_:
                    ate = container_layer.ate_estimates_[outcome_var].get('ate')
                    if isinstance(ate, np.ndarray):
                        tg_idx = self.treatment_groups.index(treatment_group)
                        container_cost += abs(ate[tg_idx])
                    else:
                        container_cost += abs(ate)

            # Resource layer direct effects
            resource_cost = 0
            if 'cost' in resource_layer.ate_estimates_:
                ate = resource_layer.ate_estimates_['cost'].get('ate')
                if isinstance(ate, np.ndarray):
                    tg_idx = self.treatment_groups.index(treatment_group)
                    resource_cost = abs(ate[tg_idx])
                else:
                    resource_cost = abs(ate)

            results.append({
                'treatment': treatment_group,
                'container_layer_effect': container_cost,
                'resource_layer_direct_effect': resource_cost,
                'total_effect': container_cost + resource_cost,
                'primary_bottleneck': 'container' if container_cost > resource_cost else 'resource'
            })

        return pd.DataFrame(results)
