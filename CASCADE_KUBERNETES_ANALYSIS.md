# Multi-Layer Cascade Causal Analysis for Kubernetes

A sophisticated framework for understanding how application variations cascade through Kubernetes infrastructure layers to affect resource usage and costs.

## Executive Summary

This implementation extends causalml to handle **multi-layer cascade causal analysis**, specifically designed for Kubernetes environments where:

1. **Application Layer** (treatments): Traffic patterns, feature flags, configurations
2. **Container Layer** (intermediate outcomes): CPU/memory requests, replica counts
3. **Resource Layer** (final outcomes): Node utilization, costs

**Key Innovation**: Model how changes propagate through layers with potentially **nonlinear effects**, enabling resource prediction from application dynamics and cost optimization.

## Problem Statement

### Traditional Single-Layer Analysis

```
Application Change → Resource Cost
                   (black box)
```

**Limitations:**
- Doesn't explain *how* changes affect costs
- Can't identify bottlenecks
- Misses cascade effects and interactions

### Multi-Layer Cascade Analysis

```
Application Change → Container Metrics → Resource Usage → Cost
     (Layer 0)          (Layer 1)         (Layer 2)
```

**Benefits:**
- Understand propagation mechanisms
- Identify which layer drives costs (bottleneck analysis)
- Decompose direct vs indirect effects
- Handle nonlinear relationships (e.g., CPU × Replicas → Cost)
- **Predict resource needs before deployment**

## Architecture

### Core Components

```
causalml/inference/cascade/
├── base.py                 # Core cascade framework
│   ├── CascadeLayer       # Single layer representation
│   └── CascadeCausalModel # Multi-layer orchestration
├── kubernetes.py          # Kubernetes-specific implementation
│   ├── KubernetesDataGenerator      # Synthetic data generation
│   └── KubernetesCascadeModel       # K8s-optimized model
├── visualize.py           # Visualization utilities
└── README.md              # Detailed documentation

examples/
├── kubernetes_cascade_analysis.py        # Full demonstration
└── kubernetes_cascade_simple_test.py     # Validation tests
```

### Key Classes

#### 1. CascadeLayer
Represents a single layer in the causal cascade.

```python
layer = CascadeLayer(
    name='container_layer',
    outcome_vars=['cpu_request', 'memory_request', 'replica_count'],
    learner=XGBTRegressor(),  # Any causalml meta-learner
    nonlinear=True
)
```

#### 2. CascadeCausalModel
Orchestrates multi-layer causal inference.

```python
model = CascadeCausalModel(
    layers=[container_layer, resource_layer],
    treatment_var='traffic_pattern',
    control_name='control'
)

model.fit(X, treatment, outcomes)
effects = model.predict_cascade_effects(X_test)
```

#### 3. KubernetesCascadeModel
Kubernetes-specific model with built-in layers and analyses.

```python
model = KubernetesCascadeModel(
    container_learner=XGBTRegressor(),
    resource_learner=XGBTRegressor()
)

model.fit(X, treatment, outcomes)
savings = model.estimate_cost_savings(X_test)
bottlenecks = model.analyze_bottlenecks()
```

## Quick Start

### Installation

```bash
# Install causalml (if not already installed)
cd causalml
pip install -e .

# Or install dependencies manually
pip install numpy pandas scikit-learn xgboost matplotlib seaborn
```

### Basic Usage

```python
from causalml.inference.cascade import (
    KubernetesCascadeModel,
    KubernetesDataGenerator
)

# 1. Generate synthetic data
generator = KubernetesDataGenerator(n_samples=2000, random_state=42)
data = generator.generate()

X = data['X']
treatment = data['treatment']
outcomes = data['outcomes']

# 2. Create and fit model
model = KubernetesCascadeModel()
model.fit(X, treatment, outcomes)

# 3. Analyze results
ate_summary = model.get_ate_summary()
print(ate_summary)

# 4. Predict resource impacts
effects = model.predict_cascade_effects(X_test)
print(effects['resource_layer']['cost'])

# 5. Estimate cost savings
savings = model.estimate_cost_savings(X_test)
print(savings)
```

### Running the Example

```bash
# Simple validation test (no external dependencies)
python examples/kubernetes_cascade_simple_test.py

# Full demonstration (requires causalml installation)
python examples/kubernetes_cascade_analysis.py
```

## Use Cases

### 1. Cost Optimization

**Problem**: Which traffic pattern minimizes resource costs?

```python
model.fit(X, traffic_pattern, outcomes)
savings = model.estimate_cost_savings(X_test)

best = savings.loc[savings['potential_savings'].idxmax()]
print(f"Switch to: {best['treatment']}")
print(f"Save: ${best['potential_savings']:.2f}")
```

**Output:**
```
Switch to: optimized_pattern
Save: $15,432.50
```

### 2. Capacity Planning

**Problem**: How much capacity needed for planned application changes?

```python
# Simulate future scenario
X_future = create_scenario(traffic_increase=2.0, new_features=True)

# Predict resource impacts
effects = model.predict_cascade_effects(X_future)
cpu_increase = effects['resource_layer']['node_cpu_usage'].mean()
cost_increase = effects['resource_layer']['cost'].mean()

print(f"Expected CPU increase: {cpu_increase:.1f}%")
print(f"Expected cost increase: ${cost_increase:.2f}")
```

### 3. Bottleneck Identification

**Problem**: Which layer drives resource costs?

```python
bottlenecks = model.analyze_bottlenecks()
print(bottlenecks)
```

**Output:**
```
      treatment  container_layer_effect  resource_layer_effect  primary_bottleneck
 high_traffic                     8.5                    3.2           container
bursty_traffic                    6.2                    5.1           container
```

**Insight**: Optimize container resource requests first.

### 4. Feature Flag Impact Analysis

**Problem**: What's the resource cost of enabling a new feature?

```python
model.fit(X, feature_flag, outcomes)
ate = model.get_ate_summary()

feature_cost = ate[
    (ate['layer'] == 'resource_layer') &
    (ate['outcome'] == 'cost') &
    (ate['treatment_group'] == 'feature_enabled')
]['ate'].values[0]

print(f"Feature cost: ${feature_cost:.2f} per instance")
```

### 5. A/B Test Resource Analysis

**Problem**: Which variant is more resource-efficient?

```python
model.fit(X, ab_variant, outcomes)
effects = model.predict_cascade_effects(X_test)

variant_a_cost = effects['resource_layer']['cost'][:, 0].mean()
variant_b_cost = effects['resource_layer']['cost'][:, 1].mean()

print(f"Variant A: ${variant_a_cost:.2f}")
print(f"Variant B: ${variant_b_cost:.2f}")
print(f"Difference: ${abs(variant_a_cost - variant_b_cost):.2f}")
```

## Handling Nonlinear Effects

### Why Nonlinearity Matters

Resource usage often has nonlinear relationships:

```
CPU Request × Replicas → Nonlinear Cost
High CPU + High Replicas = Superlinear scaling
```

### Implementation

**1. Nonlinear Base Learners**

```python
from causalml.inference.meta import XGBTRegressor

# XGBoost captures nonlinearities through tree splits
learner = XGBTRegressor(max_depth=6, n_estimators=100)

model = KubernetesCascadeModel(
    container_learner=learner,
    resource_learner=learner
)
```

**2. Cascade Interactions**

The cascade structure naturally creates interactions:

```python
# Layer 1: Estimate container effects
Container CPU = f(Treatment, Covariates)
Replicas = g(Treatment, Covariates)

# Layer 2: Container outcomes affect resource layer
Resource Cost = h(Treatment, Covariates, Container CPU, Replicas)
                                         ^^^^^^^^^^^^^^^^^^^^^^^^
                                         Interaction captured here
```

**3. Synthetic Data with Nonlinearities**

```python
generator = KubernetesDataGenerator(
    nonlinear=True,  # Enable nonlinear data generation
    noise_level=0.1
)

# Generates data with:
# - Quadratic effects
# - Interaction terms
# - Cascade amplifications
```

## Data Requirements

### Input Format

**1. Covariates (X)**: `pd.DataFrame`

```python
X = pd.DataFrame({
    'app_type_web': [1, 0, 1, ...],
    'app_type_api': [0, 1, 0, ...],
    'region_us_east': [1, 0, 0, ...],
    'baseline_requests': [100, 250, 180, ...],
    'baseline_latency': [50, 75, 60, ...],
    ...
})
```

**2. Treatment**: `np.ndarray`

```python
treatment = np.array(['control', 'high_traffic', 'control', ...])
```

**3. Outcomes**: `Dict[str, Dict[str, np.ndarray]]`

```python
outcomes = {
    'container_layer': {
        'cpu_request': np.array([0.5, 1.2, 0.6, ...]),
        'memory_request': np.array([1.0, 2.1, 1.1, ...]),
        'replica_count': np.array([3, 5, 3, ...])
    },
    'resource_layer': {
        'node_cpu_usage': np.array([40, 75, 42, ...]),
        'node_memory_usage': np.array([60, 85, 63, ...]),
        'cost': np.array([100, 180, 105, ...])
    }
}
```

### Sample Size Recommendations

| Analysis Type | Minimum Samples | Recommended |
|--------------|-----------------|-------------|
| Basic ATE | 500 per treatment | 1000+ per treatment |
| Heterogeneity | 1000 total | 2000+ total |
| Nonlinear effects | 1500 total | 3000+ total |

### Collecting Real Kubernetes Data

#### From Prometheus

```python
from prometheus_api_client import PrometheusConnect

prom = PrometheusConnect(url="http://prometheus:9090")

# Query container metrics
cpu_query = 'container_cpu_usage_seconds_total{pod=~"app-.*"}'
memory_query = 'container_memory_usage_bytes{pod=~"app-.*"}'

# Query node metrics
node_cpu_query = 'node_cpu_seconds_total'
node_memory_query = 'node_memory_MemAvailable_bytes'

# Convert to DataFrame
# ... (implementation depends on your Prometheus setup)
```

#### From kubectl

```bash
# Export pod metrics
kubectl top pods --all-namespaces > pod_metrics.csv

# Export node metrics
kubectl top nodes > node_metrics.csv
```

## Theoretical Foundation

### Causal Estimands

The cascade model estimates:

**1. Layer 1 Effects** (Container Layer)
```
τ₁ = E[Y₁(1) - Y₁(0) | X]
```
Effect of treatment on container metrics.

**2. Layer 2 Total Effects** (Resource Layer)
```
τ₂ = E[Y₂(1) - Y₂(0) | X]
```
Total effect of treatment on resource metrics.

**3. Direct Effects**
```
τ_direct = E[Y₂(1, M(0)) - Y₂(0, M(0)) | X]
```
Effect not mediated by container layer.

**4. Indirect Effects** (Mediation)
```
τ_indirect = τ₂ - τ_direct
```
Effect mediated through container layer.

### Assumptions

1. **Conditional Ignorability**:
   - $(Y_0, Y_1) \perp T | X$ at each layer
   - No unmeasured confounders

2. **Positivity**:
   - $0 < P(T=t|X) < 1$
   - All treatments possible for all covariate patterns

3. **SUTVA**:
   - No interference between units
   - Well-defined treatments

4. **Sequential Ignorability** (for mediation):
   - $(Y(t, m), M(t')) \perp M | T=t, X$
   - No unmeasured mediator-outcome confounders

## Limitations and Caveats

### 1. Confounding
- **Issue**: Unmeasured confounders bias estimates
- **Mitigation**: Include comprehensive covariates, use propensity scores, sensitivity analysis

### 2. Temporal Dynamics
- **Issue**: Framework assumes instant cascade, ignores time lags
- **Mitigation**: Add time as covariate, use time-series methods for dynamic analysis

### 3. Feedback Loops
- **Issue**: Assumes unidirectional cascade (no cycles)
- **Example**: Autoscaling creates feedback: Cost → Scaling Decision → Resources → Cost
- **Mitigation**: Model as separate time periods, structural equation models

### 4. Interference
- **Issue**: One pod's resource usage may affect others (resource contention)
- **Mitigation**: Cluster-level randomization, network-aware models

### 5. Measurement Error
- **Issue**: Container metrics may be noisy or incomplete
- **Mitigation**: Data cleaning, robust estimators, multiple metrics

### 6. External Validity
- **Issue**: Estimates may not generalize to different clusters/workloads
- **Mitigation**: Cross-cluster validation, covariate adjustment

## Advanced Topics

### Custom Learners

Use any causalml meta-learner:

```python
from causalml.inference.meta import (
    TLearner,
    XLearner,
    DRLearner,
    BaseSLearner
)
from sklearn.ensemble import RandomForestRegressor

# DR-Learner with Random Forest
dr_learner = DRLearner(learner=RandomForestRegressor(n_estimators=100))

model = KubernetesCascadeModel(
    container_learner=dr_learner,
    resource_learner=dr_learner
)
```

### Propensity Score Weighting

```python
from causalml.propensity import ElasticNetPropensityModel

# Compute propensity scores
p_model = ElasticNetPropensityModel()
p_scores = p_model.fit_predict(X, treatment)

# Fit with propensity scores
model.fit(X, treatment, outcomes, p=p_scores)
```

### Adding More Layers

```python
network_layer = CascadeLayer(
    name='network_layer',
    outcome_vars=['bandwidth', 'latency', 'packet_loss'],
    learner=XGBTRegressor()
)

storage_layer = CascadeLayer(
    name='storage_layer',
    outcome_vars=['iops', 'throughput', 'storage_cost'],
    learner=XGBTRegressor()
)

model = CascadeCausalModel(
    layers=[container_layer, network_layer, storage_layer, resource_layer],
    treatment_var='workload_type'
)
```

### Heterogeneous Treatment Effects

```python
# Predict individual treatment effects
effects = model.predict_cascade_effects(X_test)
cost_effects = effects['resource_layer']['cost']

# Analyze heterogeneity
import matplotlib.pyplot as plt

plt.hist(cost_effects[:, 0], bins=30, alpha=0.7, label='High Traffic')
plt.hist(cost_effects[:, 1], bins=30, alpha=0.7, label='Bursty Traffic')
plt.xlabel('Individual Treatment Effect on Cost')
plt.ylabel('Frequency')
plt.legend()
plt.show()
```

### Sensitivity Analysis

```python
# Test robustness to confounding
from causalml.metrics import sensitivity

# Simulate unmeasured confounder
for rho in [0, 0.1, 0.2, 0.3]:  # Confounder-treatment correlation
    # Adjust estimates...
    # (implementation depends on specific sensitivity method)
```

## Performance Optimization

### Large Datasets

```python
# Use sampling for bootstrap CI
model.fit(X, treatment, outcomes)

ate, ate_lb, ate_ub = model.layers[0].fitted_learners_['cpu_request'].estimate_ate(
    X, treatment, outcomes['container_layer']['cpu_request'],
    bootstrap_ci=True,
    n_bootstraps=100,  # Reduce for speed
    bootstrap_size=1000  # Sample size per bootstrap
)
```

### Parallel Processing

```python
# XGBoost uses parallelism by default
learner = XGBTRegressor(
    n_jobs=-1,  # Use all CPU cores
    n_estimators=100
)
```

## Validation

### Cross-Validation

```python
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)

ate_estimates = []
for train_idx, test_idx in kf.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    # ... split treatment and outcomes

    model.fit(X_train, treatment_train, outcomes_train)
    ate = model.get_ate_summary()
    ate_estimates.append(ate)

# Analyze stability of estimates
```

### Synthetic Data Validation

```python
# Generate data with known ground truth
generator = KubernetesDataGenerator(...)
data = generator.generate()

# Fit model
model.fit(data['X'], data['treatment'], data['outcomes'])

# Compare estimates to ground truth
estimated_ate = model.get_ate_summary()
true_effects = data['true_effects']

# Calculate bias
bias = estimated_ate['ate'].values - true_effects['true_ate'].values
print(f"Mean bias: {bias.mean():.3f}")
```

## Integration with Existing Systems

### Kubernetes Autoscaling

```python
# Predict resource needs for autoscaling decision
current_metrics = get_current_metrics()  # From Prometheus
predicted_effects = model.predict_cascade_effects(current_metrics)

target_replicas = compute_optimal_replicas(predicted_effects)
kubectl_scale(deployment, replicas=target_replicas)
```

### CI/CD Pipeline

```bash
# Pre-deployment cost estimation
python estimate_deployment_cost.py \
    --deployment-config new-config.yaml \
    --model-path cascade_model.pkl \
    --output cost-estimate.json
```

### Monitoring Dashboard

```python
# Real-time cost attribution
import streamlit as st

st.title("Kubernetes Cost Attribution Dashboard")

# Load model
model = load_cascade_model('model.pkl')

# Get current state
current_state = fetch_current_metrics()

# Predict counterfactuals
effects = model.predict_cascade_effects(current_state)

# Display
st.metric("Current Cost", f"${current_cost:.2f}")
st.metric("Predicted with Optimization", f"${optimized_cost:.2f}")
st.metric("Potential Savings", f"${savings:.2f}")
```

## Future Extensions

### 1. Temporal Cascade
Model time lags between layers:
```python
CascadeLayer(
    name='container_layer',
    outcome_vars=['cpu_request'],
    time_lag=timedelta(minutes=5)
)
```

### 2. Continuous Treatments
Support continuous treatment variables:
```python
# Traffic volume as continuous treatment
treatment = np.array([100, 250, 180, ...])  # Requests per second
```

### 3. Multi-Cluster Analysis
Analyze effects across multiple clusters:
```python
CascadeCausalModel(
    layers=[...],
    cluster_var='cluster_id',
    cluster_effects=True
)
```

### 4. Causal Discovery
Automatically learn cascade structure:
```python
from causalml.discovery import discover_cascade_structure

layers = discover_cascade_structure(data, algorithm='pc')
```

## FAQ

**Q: Can I use this with real-time data?**
A: Yes, but you'll need to retrain periodically. Consider online learning approaches for continuously updated models.

**Q: How do I handle missing data?**
A: Use imputation (mean/median/model-based) or robust estimators. Most meta-learners handle missing data in covariates.

**Q: What if my layers don't follow a strict hierarchy?**
A: The current implementation assumes a directed acyclic graph (DAG). For complex dependencies, consider structural equation models.

**Q: Can I use this for other cloud platforms (AWS, Azure, GCP)?**
A: Yes! The framework is general. Create your own cascade structure:
```python
ec2_layer = CascadeLayer(name='ec2_instances', ...)
ebs_layer = CascadeLayer(name='ebs_volumes', ...)
```

**Q: How accurate are the estimates?**
A: Accuracy depends on sample size, confounding control, and model specification. Validate with cross-validation and synthetic data.

## Citation

If you use this framework in your research or production systems, please cite:

```bibtex
@software{causalml_cascade_kubernetes,
  title={Multi-Layer Cascade Causal Analysis for Kubernetes},
  author={CausalML Contributors},
  year={2024},
  url={https://github.com/uber/causalml}
}
```

## Support and Contributing

- **Issues**: https://github.com/uber/causalml/issues
- **Documentation**: https://causalml.readthedocs.io/
- **Contributing**: See CONTRIBUTING.md

## License

Apache License 2.0 (same as causalml)

---

**Happy Analyzing! 🚀**

For questions or feedback, please open an issue on GitHub.
