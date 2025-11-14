# Cascade Causal Inference for Multi-Layer Systems

This module provides a framework for **multi-layer cascade causal analysis**, enabling you to understand how treatments propagate through hierarchical systems with potentially nonlinear effects.

## Overview

Traditional causal inference analyzes single-layer cause-and-effect relationships:

```
Treatment → Outcome
```

Cascade causal inference handles multi-layer systems where:

```
Treatment → Intermediate Outcomes (Layer 1) → Final Outcomes (Layer 2) → ...
```

This is particularly valuable for understanding:
- How changes propagate through complex systems
- Direct vs indirect effects
- Mediation and pathway analysis
- Resource optimization in hierarchical architectures

## Kubernetes Use Case

The canonical use case is **Kubernetes resource optimization**:

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 0: User Application                                   │
│ Treatment: Traffic patterns, feature flags, configurations  │
└──────────────────┬──────────────────────────────────────────┘
                   │ (affects)
                   ▼
┌─────────────────────────────────────────────────────────────┐
│ Layer 1: Container Layer                                    │
│ Outcomes: CPU requests, memory requests, replica counts     │
└──────────────────┬──────────────────────────────────────────┘
                   │ (affects)
                   ▼
┌─────────────────────────────────────────────────────────────┐
│ Layer 2: Resource Layer                                     │
│ Outcomes: Node CPU usage, node memory usage, cost          │
└─────────────────────────────────────────────────────────────┘
```

**Key Question**: How do application variations affect resource usage and cost?

**Key Benefit**: Predict resource costs from application dynamics, enabling optimization before deployment.

## Installation

```bash
pip install causalml
```

The cascade module is included in causalml under `causalml.inference.cascade`.

## Quick Start

### Basic Example

```python
from causalml.inference.cascade import (
    KubernetesCascadeModel,
    KubernetesDataGenerator
)
from causalml.inference.meta import XGBTRegressor

# 1. Generate synthetic Kubernetes data
generator = KubernetesDataGenerator(n_samples=2000, random_state=42)
data = generator.generate()

X = data['X']  # Covariates (app type, region, etc.)
treatment = data['treatment']  # Traffic patterns
outcomes = data['outcomes']  # Metrics at each layer

# 2. Create cascade model
model = KubernetesCascadeModel(
    container_learner=XGBTRegressor(),
    resource_learner=XGBTRegressor()
)

# 3. Fit the model
model.fit(X, treatment, outcomes)

# 4. Analyze results
ate_summary = model.get_ate_summary()
print(ate_summary)

# 5. Predict effects for new data
effects = model.predict_cascade_effects(X_test)

# 6. Estimate cost savings
savings = model.estimate_cost_savings(X_test)
print(savings)
```

### Understanding the Results

The model estimates:

1. **Average Treatment Effects (ATE)** at each layer
2. **Individual Treatment Effects** for each unit
3. **Total Effects**: Direct + indirect effects through the cascade
4. **Cost Savings**: Potential optimization opportunities

## Core Components

### 1. CascadeLayer

Represents a single layer in the causal cascade.

```python
from causalml.inference.cascade import CascadeLayer
from causalml.inference.meta import XGBTRegressor

layer = CascadeLayer(
    name='container_layer',
    outcome_vars=['cpu_request', 'memory_request', 'replica_count'],
    covariate_vars=['app_type', 'region'],
    learner=XGBTRegressor(),
    nonlinear=True
)
```

**Parameters**:
- `name`: Layer identifier
- `outcome_vars`: Variables to estimate at this layer
- `covariate_vars`: Features affecting outcomes
- `learner`: Any causalml meta-learner (T-learner, X-learner, DR-learner, etc.)
- `nonlinear`: Whether to model nonlinear relationships

### 2. CascadeCausalModel

Orchestrates multi-layer causal inference.

```python
from causalml.inference.cascade import CascadeCausalModel, CascadeLayer
from causalml.inference.meta import XGBTRegressor

# Define layers
layer1 = CascadeLayer(
    name='container_layer',
    outcome_vars=['cpu_request', 'memory_request'],
    learner=XGBTRegressor()
)

layer2 = CascadeLayer(
    name='resource_layer',
    outcome_vars=['node_cpu', 'cost'],
    learner=XGBTRegressor()
)

# Create cascade model
model = CascadeCausalModel(
    layers=[layer1, layer2],
    treatment_var='traffic_pattern',
    control_name='control'
)

# Fit
model.fit(X, treatment, outcomes)
```

**Key Methods**:
- `fit(X, treatment, outcomes)`: Fit the cascade model
- `predict_cascade_effects(X)`: Predict treatment effects at each layer
- `get_ate_summary()`: Get average treatment effects summary
- `plot_cascade_flow()`: Visualize the cascade

### 3. KubernetesCascadeModel

Specialized cascade model for Kubernetes environments.

```python
from causalml.inference.cascade import KubernetesCascadeModel

model = KubernetesCascadeModel(
    container_learner=XGBTRegressor(),
    resource_learner=XGBTRegressor()
)

model.fit(X, treatment, outcomes)

# Kubernetes-specific analyses
savings = model.estimate_cost_savings(X)
bottlenecks = model.analyze_bottlenecks()
```

**Additional Methods**:
- `estimate_cost_savings(X)`: Estimate cost optimization opportunities
- `analyze_bottlenecks()`: Identify which layer drives costs

### 4. KubernetesDataGenerator

Generate synthetic Kubernetes metrics for testing.

```python
from causalml.inference.cascade import KubernetesDataGenerator

generator = KubernetesDataGenerator(
    n_samples=1000,
    random_state=42,
    noise_level=0.1,
    nonlinear=True
)

data = generator.generate()
```

## Advanced Usage

### Custom Treatment Configurations

```python
treatment_configs = {
    'control': {
        'container_cpu_effect': 0.0,
        'cost_effect': 0.0,
    },
    'high_traffic': {
        'container_cpu_effect': 0.6,
        'cost_effect': 0.8,
    },
    'feature_enabled': {
        'container_cpu_effect': 0.4,
        'cost_effect': 0.5,
    }
}

generator = KubernetesDataGenerator(
    treatment_configs=treatment_configs,
    n_samples=2000
)
```

### Using Different Meta-Learners

```python
from causalml.inference.meta import (
    XGBTRegressor,
    TLearner,
    XLearner,
    DRLearner
)

# Use DR-learner for doubly robust estimation
model = KubernetesCascadeModel(
    container_learner=DRLearner(learner=XGBRegressor()),
    resource_learner=DRLearner(learner=XGBRegressor())
)
```

### Heterogeneous Treatment Effects

```python
# Predict individual treatment effects
effects = model.predict_cascade_effects(X_test)

# Analyze heterogeneity
container_cpu_effects = effects['container_layer']['cpu_request']

print(f"Mean effect: {np.mean(container_cpu_effects)}")
print(f"Std effect: {np.std(container_cpu_effects)}")
print(f"Min effect: {np.min(container_cpu_effects)}")
print(f"Max effect: {np.max(container_cpu_effects)}")
```

### Visualization

```python
from causalml.inference.cascade.visualize import (
    plot_cascade_effects_heatmap,
    plot_layer_comparison,
    plot_cost_savings_analysis,
    create_cascade_report
)

# Heatmap of effects
plot_cascade_effects_heatmap(model)

# Compare layers
plot_layer_comparison(model)

# Cost analysis
plot_cost_savings_analysis(model, X_test)

# Comprehensive report
report = create_cascade_report(model, X_test,
                               output_path='cascade_report.csv')
```

## Handling Nonlinear Effects

The framework supports nonlinear relationships in two ways:

### 1. Nonlinear Base Learners

Use models that can capture nonlinearities:

```python
from xgboost import XGBRegressor
from causalml.inference.meta import TLearner

# XGBoost naturally handles nonlinearities
learner = TLearner(learner=XGBRegressor(max_depth=6))
```

### 2. Cascade Interactions

The cascade itself creates nonlinear effects:

```
Container CPU (Layer 1) × Replicas (Layer 1) → Cost (Layer 2)
```

This is captured by:
1. Estimating effects at Layer 1
2. Using Layer 1 outcomes as covariates for Layer 2
3. Flexible learners (XGBoost, neural networks) capture interactions

## Real-World Applications

### 1. Kubernetes Cost Optimization

```python
# Identify cost-saving opportunities
savings = model.estimate_cost_savings(X_current)

best_treatment = savings.loc[savings['potential_savings'].idxmax()]
print(f"Switch to: {best_treatment['treatment']}")
print(f"Savings: ${best_treatment['potential_savings']:.2f}")
```

### 2. Capacity Planning

```python
# Predict resource needs for planned application changes
X_future = create_future_scenario(traffic_increase=2.0)
effects = model.predict_cascade_effects(X_future)

predicted_cpu = effects['resource_layer']['node_cpu_usage']
print(f"Expected CPU increase: {np.mean(predicted_cpu):.2f}%")
```

### 3. Bottleneck Identification

```python
# Find which layer drives costs
bottlenecks = model.analyze_bottlenecks()
print(bottlenecks)

# Focus optimization on the bottleneck layer
```

### 4. A/B Testing Analysis

```python
# Estimate impact of feature flags on resources
model.fit(X, feature_flag, outcomes)
ate = model.get_ate_summary()

# Decide whether to enable feature based on cost/benefit
```

## Data Requirements

### Input Format

**Covariates (X)**: `pd.DataFrame`
- Rows: Samples (e.g., application instances)
- Columns: Features (e.g., app_type, region, baseline_requests)

**Treatment**: `np.ndarray` or `pd.Series`
- Treatment assignment for each sample
- Can be categorical (e.g., 'control', 'high_traffic')

**Outcomes**: `Dict[str, Dict[str, np.ndarray]]`
```python
outcomes = {
    'container_layer': {
        'cpu_request': np.array([...]),
        'memory_request': np.array([...]),
        'replica_count': np.array([...])
    },
    'resource_layer': {
        'node_cpu_usage': np.array([...]),
        'node_memory_usage': np.array([...]),
        'cost': np.array([...])
    }
}
```

### Sample Size Recommendations

- **Minimum**: 500 samples per treatment group
- **Recommended**: 1000+ samples per treatment group
- **For heterogeneity analysis**: 2000+ samples total

### Handling Real Kubernetes Data

```python
import pandas as pd

# Load Prometheus metrics
df = pd.read_csv('kubernetes_metrics.csv')

# Prepare covariates
X = df[['app_type', 'region', 'cluster_size', ...]]
X = pd.get_dummies(X)  # One-hot encode categoricals

# Treatment: e.g., traffic pattern or configuration
treatment = df['traffic_pattern'].values

# Outcomes by layer
outcomes = {
    'container_layer': {
        'cpu_request': df['container_cpu_request'].values,
        'memory_request': df['container_memory_request'].values,
        'replica_count': df['replica_count'].values,
    },
    'resource_layer': {
        'node_cpu_usage': df['node_cpu_percent'].values,
        'node_memory_usage': df['node_memory_percent'].values,
        'cost': df['hourly_cost'].values,
    }
}

# Fit model
model.fit(X, treatment, outcomes)
```

## Theoretical Background

### Cascade Effects

The cascade model estimates:

1. **Layer 1 (Container) Effects**:
   - Treatment → Container metrics
   - $\tau_1 = E[Y_1(1) - Y_1(0) | X]$

2. **Layer 2 (Resource) Effects**:
   - Treatment → Resource metrics (direct + indirect)
   - Direct: Treatment → Resource
   - Indirect: Treatment → Container → Resource (mediation)
   - $\tau_2 = E[Y_2(1) - Y_2(0) | X]$

3. **Total Effect**:
   - $\tau_{total} = \tau_{direct} + \tau_{indirect}$

### Mediation Analysis

The cascade framework performs a form of mediation analysis:

- **Mediator**: Container layer outcomes
- **Exposure**: Application treatment
- **Outcome**: Resource layer metrics

### Assumptions

1. **Conditional Ignorability**: $(Y_0, Y_1) \perp T | X$
   - No unmeasured confounding at each layer

2. **Positivity**: $0 < P(T=t|X) < 1$
   - All treatments have non-zero probability

3. **SUTVA**: No interference between units
   - One unit's treatment doesn't affect another's outcome

4. **Sequential Ignorability** (for mediation):
   - No unmeasured mediator-outcome confounding

## Limitations and Caveats

1. **Confounding**: Assumes no unmeasured confounders at each layer
2. **Time lag**: Doesn't model temporal dynamics between layers
3. **Feedback loops**: Assumes unidirectional cascade (no cycles)
4. **Interference**: Assumes no spillover effects between units
5. **Mediator measurement**: Requires accurate intermediate outcome measurement

## Extensions

### Adding More Layers

```python
layer3 = CascadeLayer(
    name='network_layer',
    outcome_vars=['bandwidth', 'latency'],
    learner=XGBTRegressor()
)

model = CascadeCausalModel(
    layers=[container_layer, resource_layer, layer3],
    treatment_var='traffic_pattern'
)
```

### Custom Learners

```python
from causalml.inference.meta import BaseTLearner
from sklearn.neural_network import MLPRegressor

# Use neural networks for highly nonlinear relationships
nn_learner = BaseTLearner(learner=MLPRegressor(
    hidden_layer_sizes=(100, 50),
    activation='relu'
))

model = KubernetesCascadeModel(
    container_learner=nn_learner,
    resource_learner=nn_learner
)
```

### Propensity Weighting

```python
from causalml.propensity import ElasticNetPropensityModel

# Compute propensity scores
p_model = ElasticNetPropensityModel()
p = p_model.fit_predict(X, treatment)

# Fit with propensity scores
model.fit(X, treatment, outcomes, p=p)
```

## Examples

See the full working example:
- **Script**: `examples/kubernetes_cascade_analysis.py`
- **Run**: `python examples/kubernetes_cascade_analysis.py`

## References

1. VanderWeele, T. J. (2015). *Explanation in Causal Inference: Methods for Mediation and Interaction*. Oxford University Press.

2. Pearl, J. (2001). Direct and Indirect Effects. *Proceedings of the Seventeenth Conference on Uncertainty in Artificial Intelligence*.

3. Imai, K., Keele, L., & Tingley, D. (2010). A General Approach to Causal Mediation Analysis. *Psychological Methods*, 15(4), 309-334.

4. Athey, S., & Imbens, G. W. (2016). Recursive Partitioning for Heterogeneous Causal Effects. *PNAS*, 113(27), 7353-7360.

## Support

For issues, questions, or contributions:
- GitHub: https://github.com/uber/causalml
- Documentation: https://causalml.readthedocs.io/

## Citation

If you use this cascade causal inference framework, please cite:

```bibtex
@software{causalml_cascade,
  title={Cascade Causal Inference for Multi-Layer Systems},
  author={CausalML Contributors},
  year={2024},
  url={https://github.com/uber/causalml}
}
```
