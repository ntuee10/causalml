"""
Cascade Causal Inference Module

This module implements multi-layer cascade causal analysis for understanding
how treatments propagate through hierarchical systems.

Key components:
- CascadeLayer: Represents a single layer in the causal cascade
- CascadeCausalModel: Multi-layer causal inference framework
- KubernetesCascadeModel: Kubernetes-specific implementation
- WorkloadForecaster: Prophet-based workload forecasting
- Advanced modeling: Neural networks, ensembles, temporal models
- Scalability: Batch processing, distributed inference, model serving
"""

from .base import CascadeLayer, CascadeCausalModel
from .kubernetes import KubernetesCascadeModel, KubernetesDataGenerator

# Optional imports (may not be available)
try:
    from .forecasting import WorkloadForecaster, CascadeForecaster
    _has_forecasting = True
except ImportError:
    _has_forecasting = False

try:
    from .scalability import (
        BatchProcessor,
        IncrementalCascadeModel,
        DistributedCascadeInference,
        ModelServer,
        StreamingProcessor
    )
    _has_scalability = True
except ImportError:
    _has_scalability = False

try:
    from .modeling import (
        NeuralCausalLearner,
        EnsembleCausalLearner,
        TemporalCausalModel,
        BayesianCausalLearner
    )
    _has_advanced_modeling = True
except ImportError:
    _has_advanced_modeling = False

__all__ = [
    'CascadeLayer',
    'CascadeCausalModel',
    'KubernetesCascadeModel',
    'KubernetesDataGenerator',
]

if _has_forecasting:
    __all__.extend(['WorkloadForecaster', 'CascadeForecaster'])

if _has_scalability:
    __all__.extend([
        'BatchProcessor',
        'IncrementalCascadeModel',
        'DistributedCascadeInference',
        'ModelServer',
        'StreamingProcessor'
    ])

if _has_advanced_modeling:
    __all__.extend([
        'NeuralCausalLearner',
        'EnsembleCausalLearner',
        'TemporalCausalModel',
        'BayesianCausalLearner'
    ])
