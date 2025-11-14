"""
Kubernetes Multi-Layer Cascade Causal Analysis Example

This example demonstrates how to use the cascade causal inference framework
to analyze how application variations affect resource usage in Kubernetes
environments through multiple layers:

1. User Application Layer → 2. Container Layer → 3. Resource Layer

The analysis handles nonlinear effects and provides insights into:
- Direct and indirect treatment effects
- Cost optimization opportunities
- Bottleneck identification
- Resource prediction from application dynamics
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main demonstration of Kubernetes cascade causal analysis."""

    print("=" * 80)
    print("Kubernetes Multi-Layer Cascade Causal Analysis")
    print("=" * 80)
    print()

    # =========================================================================
    # Step 1: Generate Synthetic Kubernetes Data
    # =========================================================================
    print("Step 1: Generating synthetic Kubernetes metrics data...")
    print("-" * 80)

    from causalml.inference.cascade import KubernetesDataGenerator

    # Define treatment configurations
    treatment_configs = {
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
            'description': 'High sustained traffic load',
            'container_cpu_effect': 0.6,
            'container_memory_effect': 0.4,
            'replica_effect': 1.0,
            'resource_cpu_effect': 0.7,
            'resource_memory_effect': 0.5,
            'cost_effect': 0.8,
        },
        'bursty_traffic': {
            'description': 'Bursty/spiky traffic pattern',
            'container_cpu_effect': 0.5,
            'container_memory_effect': 0.3,
            'replica_effect': 0.7,
            'resource_cpu_effect': 0.6,
            'resource_memory_effect': 0.4,
            'cost_effect': 0.65,
        },
        'feature_enabled': {
            'description': 'New feature flag enabled (CPU-intensive)',
            'container_cpu_effect': 0.4,
            'container_memory_effect': 0.6,
            'replica_effect': 0.3,
            'resource_cpu_effect': 0.45,
            'resource_memory_effect': 0.55,
            'cost_effect': 0.5,
        },
    }

    # Generate data
    generator = KubernetesDataGenerator(
        n_samples=2000,
        treatment_configs=treatment_configs,
        random_state=42,
        noise_level=0.1,
        nonlinear=True
    )

    data = generator.generate()
    X = data['X']
    treatment = data['treatment']
    outcomes = data['outcomes']
    true_effects = data['true_effects']

    print(f"Generated {len(X)} samples")
    print(f"Features: {X.shape[1]} covariates")
    print(f"Treatment groups: {np.unique(treatment)}")
    print(f"Layers: {list(outcomes.keys())}")
    print()

    # Show treatment distribution
    treatment_counts = pd.Series(treatment).value_counts()
    print("Treatment distribution:")
    for t, count in treatment_counts.items():
        print(f"  {t}: {count} ({count/len(treatment)*100:.1f}%)")
    print()

    # =========================================================================
    # Step 2: Initialize Kubernetes Cascade Model
    # =========================================================================
    print("Step 2: Initializing Kubernetes Cascade Model...")
    print("-" * 80)

    from causalml.inference.cascade import KubernetesCascadeModel
    from causalml.inference.meta import XGBTRegressor

    # Create learners for each layer
    container_learner = XGBTRegressor(
        random_state=42,
        max_depth=5,
        n_estimators=100,
        learning_rate=0.1
    )

    resource_learner = XGBTRegressor(
        random_state=42,
        max_depth=6,
        n_estimators=100,
        learning_rate=0.1
    )

    # Initialize cascade model
    model = KubernetesCascadeModel(
        container_learner=container_learner,
        resource_learner=resource_learner,
        treatment_var='traffic_pattern',
        control_name='control',
        random_state=42
    )

    print(f"Model initialized with {len(model.layers)} layers:")
    for layer in model.layers:
        print(f"  - {layer.name}: {len(layer.outcome_vars)} outcomes")
    print()

    # =========================================================================
    # Step 3: Fit Cascade Model
    # =========================================================================
    print("Step 3: Fitting cascade model...")
    print("-" * 80)

    # Split data for training and testing
    train_size = int(0.7 * len(X))
    train_idx = np.arange(train_size)
    test_idx = np.arange(train_size, len(X))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    treatment_train, treatment_test = treatment[train_idx], treatment[test_idx]

    outcomes_train = {
        layer_name: {
            outcome_var: outcome_values[train_idx]
            for outcome_var, outcome_values in layer_outcomes.items()
        }
        for layer_name, layer_outcomes in outcomes.items()
    }

    outcomes_test = {
        layer_name: {
            outcome_var: outcome_values[test_idx]
            for outcome_var, outcome_values in layer_outcomes.items()
        }
        for layer_name, layer_outcomes in outcomes.items()
    }

    # Fit the model
    model.fit(X_train, treatment_train, outcomes_train)

    print("Model fitting complete!")
    print()

    # =========================================================================
    # Step 4: Analyze Average Treatment Effects (ATE)
    # =========================================================================
    print("Step 4: Analyzing Average Treatment Effects...")
    print("-" * 80)

    ate_summary = model.get_ate_summary()
    print("\nAverage Treatment Effects (ATE) Summary:")
    print(ate_summary.to_string(index=False))
    print()

    # =========================================================================
    # Step 5: Predict Treatment Effects on Test Set
    # =========================================================================
    print("Step 5: Predicting treatment effects on test set...")
    print("-" * 80)

    effects = model.predict_cascade_effects(X_test)

    print("Predicted treatment effects for test set:")
    for layer_name, layer_effects in effects.items():
        print(f"\n{layer_name}:")
        for outcome_var, te in layer_effects.items():
            print(f"  {outcome_var}:")
            print(f"    Shape: {te.shape}")
            print(f"    Mean effect: {np.mean(te, axis=0)}")
            print(f"    Std effect: {np.std(te, axis=0)}")
    print()

    # =========================================================================
    # Step 6: Cost Savings Analysis
    # =========================================================================
    print("Step 6: Cost savings analysis...")
    print("-" * 80)

    savings_df = model.estimate_cost_savings(X_test, baseline_treatment='control')
    print("\nCost Savings Analysis:")
    print(savings_df.to_string(index=False))
    print()

    # Identify best treatment for cost optimization
    if len(savings_df) > 0:
        best_treatment = savings_df.loc[savings_df['potential_savings'].idxmax()]
        print(f"Best treatment for cost savings: {best_treatment['treatment']}")
        print(f"  Potential savings: ${best_treatment['potential_savings']:.2f}")
        print(f"  Mean cost effect: ${best_treatment['mean_cost_effect']:.2f}")
    print()

    # =========================================================================
    # Step 7: Bottleneck Analysis
    # =========================================================================
    print("Step 7: Bottleneck analysis...")
    print("-" * 80)

    bottlenecks = model.analyze_bottlenecks()
    print("\nBottleneck Analysis (which layer drives costs):")
    print(bottlenecks.to_string(index=False))
    print()

    # =========================================================================
    # Step 8: Heterogeneous Treatment Effects
    # =========================================================================
    print("Step 8: Analyzing heterogeneous treatment effects...")
    print("-" * 80)

    # Analyze variation in treatment effects
    print("\nHeterogeneous Treatment Effect Analysis:")
    print("(How treatment effects vary across different units)\n")

    for layer_name, layer_effects in effects.items():
        print(f"{layer_name}:")
        for outcome_var, te in layer_effects.items():
            for i, treatment_group in enumerate(model.treatment_groups):
                te_i = te[:, i] if len(te.shape) > 1 else te

                print(f"  {outcome_var} ({treatment_group}):")
                print(f"    Mean: {np.mean(te_i):.3f}")
                print(f"    Std: {np.std(te_i):.3f}")
                print(f"    Min: {np.min(te_i):.3f}")
                print(f"    Max: {np.max(te_i):.3f}")
                print(f"    25th percentile: {np.percentile(te_i, 25):.3f}")
                print(f"    75th percentile: {np.percentile(te_i, 75):.3f}")
        print()

    # =========================================================================
    # Step 9: Cascade Effect Decomposition
    # =========================================================================
    print("Step 9: Cascade effect decomposition...")
    print("-" * 80)

    print("\nUnderstanding the cascade:")
    print("- Layer 1 (Container): Treatment affects container resource requests")
    print("- Layer 2 (Resource): Container changes affect node resource usage")
    print("- Total Effect = Direct Effect + Indirect Effect (through cascade)")
    print()

    # Compare direct vs total effects on cost
    container_layer = model.get_layer('container_layer')
    resource_layer = model.get_layer('resource_layer')

    print("Example: 'high_traffic' treatment cascade to cost:")

    # Container layer effects
    print("\n1. Container Layer (intermediate outcomes):")
    for outcome_var in ['cpu_request', 'memory_request', 'replica_count']:
        if outcome_var in container_layer.ate_estimates_:
            ate = container_layer.ate_estimates_[outcome_var]['ate']
            # Get high_traffic effect (usually index 0 after control)
            effect = ate[0] if isinstance(ate, np.ndarray) else ate
            print(f"   - {outcome_var}: {effect:.3f}")

    # Resource layer effects
    print("\n2. Resource Layer (final outcomes):")
    for outcome_var in ['node_cpu_usage', 'node_memory_usage', 'cost']:
        if outcome_var in resource_layer.ate_estimates_:
            ate = resource_layer.ate_estimates_[outcome_var]['ate']
            effect = ate[0] if isinstance(ate, np.ndarray) else ate
            print(f"   - {outcome_var}: {effect:.3f}")

    print()
    print("The resource layer outcomes are affected by:")
    print("  a) Direct treatment effects")
    print("  b) Indirect effects through container layer changes (CASCADE)")
    print()

    # =========================================================================
    # Step 10: Resource Prediction from Application Dynamics
    # =========================================================================
    print("Step 10: Demonstrating resource prediction from application dynamics...")
    print("-" * 80)

    print("\nKey Insight: Predicting Resource Usage from Application Variations")
    print("Once the model is fitted, we can predict resource usage changes")
    print("based solely on application-level variations (traffic patterns).")
    print()

    # Simulate a scenario: switching from control to high_traffic
    sample_idx = 0
    sample_X = X_test.iloc[[sample_idx]]

    # Predict effects for this sample
    sample_effects = model.predict_cascade_effects(sample_X)

    print(f"Scenario: Application switches to 'high_traffic' pattern")
    print(f"\nPredicted resource impacts:")

    print("\nContainer Layer changes:")
    for outcome_var in ['cpu_request', 'memory_request', 'replica_count']:
        effect = sample_effects['container_layer'][outcome_var][0, 0]
        print(f"  - {outcome_var}: {effect:+.3f}")

    print("\nResource Layer changes:")
    for outcome_var in ['node_cpu_usage', 'node_memory_usage', 'cost']:
        effect = sample_effects['resource_layer'][outcome_var][0, 0]
        print(f"  - {outcome_var}: {effect:+.3f}")

    print()
    print("This enables:")
    print("  1. Cost prediction before making application changes")
    print("  2. Resource capacity planning based on application roadmap")
    print("  3. Optimization of application configs to minimize resource cost")
    print()

    # =========================================================================
    # Step 11: Generate Comprehensive Report
    # =========================================================================
    print("Step 11: Generating comprehensive analysis report...")
    print("-" * 80)

    from causalml.inference.cascade.visualize import create_cascade_report

    report = create_cascade_report(model, X_test)

    print("\nComprehensive Cascade Analysis Report:")
    print(report.to_string(index=False))
    print()

    # Save report
    report.to_csv('/home/user/causalml/examples/kubernetes_cascade_report.csv', index=False)
    print("Report saved to: examples/kubernetes_cascade_report.csv")
    print()

    # =========================================================================
    # Summary
    # =========================================================================
    print("=" * 80)
    print("Summary")
    print("=" * 80)
    print()
    print("This demonstration showed:")
    print("  1. Multi-layer cascade causal analysis for Kubernetes")
    print("  2. Modeling nonlinear effects across layers")
    print("  3. Treatment effect estimation at each layer")
    print("  4. Cost optimization and bottleneck identification")
    print("  5. Resource prediction from application dynamics")
    print()
    print("Key Benefits:")
    print("  - Understand how application changes cascade to resource usage")
    print("  - Predict resource costs before making changes")
    print("  - Identify cost-saving opportunities")
    print("  - Optimize application configurations for efficiency")
    print()
    print("Next steps:")
    print("  - Apply to real Kubernetes metrics data")
    print("  - Integrate with monitoring systems (Prometheus, etc.)")
    print("  - Build automated cost optimization policies")
    print("  - Extend to more layers (network, storage, etc.)")
    print()
    print("=" * 80)


if __name__ == '__main__':
    main()
