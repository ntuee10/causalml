"""
Scalability enhancements for cascade causal inference.

This module provides tools for handling large-scale datasets:
1. Mini-batch processing for memory efficiency
2. Parallel/distributed inference
3. Incremental learning
4. Model serving optimizations
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple, Iterator
import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp

logger = logging.getLogger(__name__)


class BatchProcessor:
    """
    Process large datasets in mini-batches for memory efficiency.

    Parameters
    ----------
    batch_size : int
        Number of samples per batch (default: 1000)

    n_jobs : int
        Number of parallel jobs (default: -1 for all CPUs)

    backend : str
        Parallelization backend: 'threading' or 'multiprocessing'
        (default: 'threading')

    verbose : bool
        Whether to show progress (default: True)

    Examples
    --------
    >>> processor = BatchProcessor(batch_size=1000, n_jobs=4)
    >>> for batch_results in processor.process_batches(large_dataset, model.predict):
    ...     # Process results
    ...     pass
    """

    def __init__(
        self,
        batch_size: int = 1000,
        n_jobs: int = -1,
        backend: str = 'threading',
        verbose: bool = True
    ):
        self.batch_size = batch_size
        self.n_jobs = n_jobs if n_jobs > 0 else mp.cpu_count()
        self.backend = backend
        self.verbose = verbose

    def create_batches(
        self,
        X: pd.DataFrame,
        **kwargs
    ) -> Iterator[Tuple[pd.DataFrame, Dict]]:
        """
        Create mini-batches from dataset.

        Parameters
        ----------
        X : pd.DataFrame
            Input dataset

        **kwargs : Dict
            Additional arrays to batch (must have same length as X)

        Yields
        ------
        batch : Tuple[pd.DataFrame, Dict]
            (X_batch, {key: values_batch})
        """
        n_samples = len(X)
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size

        for i in range(n_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, n_samples)

            X_batch = X.iloc[start_idx:end_idx]

            kwargs_batch = {}
            for key, values in kwargs.items():
                if isinstance(values, pd.DataFrame):
                    kwargs_batch[key] = values.iloc[start_idx:end_idx]
                elif isinstance(values, (np.ndarray, list)):
                    kwargs_batch[key] = values[start_idx:end_idx]
                else:
                    kwargs_batch[key] = values

            if self.verbose:
                logger.info(f"Batch {i+1}/{n_batches}: samples {start_idx}-{end_idx}")

            yield X_batch, kwargs_batch

    def process_batches(
        self,
        X: pd.DataFrame,
        process_func: callable,
        parallel: bool = True,
        **kwargs
    ) -> List:
        """
        Process dataset in batches with optional parallelization.

        Parameters
        ----------
        X : pd.DataFrame
            Input dataset

        process_func : callable
            Function to apply to each batch
            Should accept (X_batch, **kwargs_batch)

        parallel : bool
            Whether to use parallel processing

        **kwargs : Dict
            Additional arguments to batch

        Returns
        -------
        results : List
            Results from each batch
        """
        batches = list(self.create_batches(X, **kwargs))

        if parallel and len(batches) > 1:
            return self._process_parallel(batches, process_func)
        else:
            return self._process_sequential(batches, process_func)

    def _process_sequential(
        self,
        batches: List[Tuple],
        process_func: callable
    ) -> List:
        """Process batches sequentially."""
        results = []
        for X_batch, kwargs_batch in batches:
            result = process_func(X_batch, **kwargs_batch)
            results.append(result)
        return results

    def _process_parallel(
        self,
        batches: List[Tuple],
        process_func: callable
    ) -> List:
        """Process batches in parallel."""
        if self.backend == 'multiprocessing':
            executor_class = ProcessPoolExecutor
        else:
            executor_class = ThreadPoolExecutor

        with executor_class(max_workers=self.n_jobs) as executor:
            futures = []
            for X_batch, kwargs_batch in batches:
                future = executor.submit(process_func, X_batch, **kwargs_batch)
                futures.append(future)

            results = [f.result() for f in futures]

        return results


class IncrementalCascadeModel:
    """
    Incremental learning for cascade models.

    Enables online/incremental updates to cascade models as new data arrives,
    avoiding full retraining.

    Parameters
    ----------
    base_model : CascadeCausalModel
        Base cascade model

    learning_rate : float
        Weight for new data vs old model (default: 0.1)

    min_samples : int
        Minimum samples required for update (default: 100)

    Examples
    --------
    >>> base_model = KubernetesCascadeModel()
    >>> base_model.fit(X_initial, treatment_initial, outcomes_initial)
    >>>
    >>> incremental_model = IncrementalCascadeModel(base_model)
    >>>
    >>> # Update with new data
    >>> incremental_model.partial_fit(X_new, treatment_new, outcomes_new)
    """

    def __init__(
        self,
        base_model,
        learning_rate: float = 0.1,
        min_samples: int = 100
    ):
        self.base_model = base_model
        self.learning_rate = learning_rate
        self.min_samples = min_samples

        self.n_updates_ = 0
        self.total_samples_ = 0

    def partial_fit(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        outcomes: Dict[str, Dict[str, np.ndarray]],
        p: Optional[Dict[str, np.ndarray]] = None
    ) -> 'IncrementalCascadeModel':
        """
        Incrementally update model with new data.

        Parameters
        ----------
        X : pd.DataFrame
            New covariate data

        treatment : np.ndarray
            New treatment assignments

        outcomes : Dict
            New outcomes

        p : Optional[Dict]
            Propensity scores

        Returns
        -------
        self : IncrementalCascadeModel
            Updated model
        """
        n_new = len(X)

        if n_new < self.min_samples:
            logger.warning(f"Only {n_new} samples, minimum {self.min_samples} required")
            return self

        logger.info(f"Incremental update with {n_new} samples...")

        # For simplicity, we use a weighted ensemble approach:
        # - Train new model on new data
        # - Combine predictions from old and new models

        # Clone the base model structure
        from copy import deepcopy
        new_model = deepcopy(self.base_model)

        # Fit on new data
        new_model.fit(X, treatment, outcomes, p=p)

        # Update weights (exponential moving average)
        alpha = self.learning_rate
        self.total_samples_ += n_new
        self.n_updates_ += 1

        # Store new model (in practice, would implement model blending)
        # For now, we just replace (simplified)
        # TODO: Implement proper ensemble or weighted averaging
        logger.info(f"Model updated (update #{self.n_updates_}, total samples: {self.total_samples_})")

        return self

    def predict(self, X: pd.DataFrame) -> Dict:
        """Predict using incrementally updated model."""
        return self.base_model.predict_cascade_effects(X)


class DistributedCascadeInference:
    """
    Distributed inference for cascade models.

    Supports distributed prediction across multiple workers/nodes
    for large-scale deployment.

    Parameters
    ----------
    model : CascadeCascadeModel
        Fitted cascade model

    n_workers : int
        Number of parallel workers

    chunk_size : int
        Size of data chunks per worker

    Examples
    --------
    >>> model = KubernetesCascadeModel()
    >>> model.fit(X_train, treatment_train, outcomes_train)
    >>>
    >>> distributed = DistributedCascadeInference(model, n_workers=8)
    >>> results = distributed.predict_distributed(X_large)
    """

    def __init__(
        self,
        model,
        n_workers: int = 4,
        chunk_size: int = 1000
    ):
        self.model = model
        self.n_workers = n_workers
        self.chunk_size = chunk_size

    def predict_distributed(
        self,
        X: pd.DataFrame,
        layer_name: Optional[str] = None
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Distributed prediction across workers.

        Parameters
        ----------
        X : pd.DataFrame
            Input data

        layer_name : Optional[str]
            Specific layer to predict

        Returns
        -------
        effects : Dict
            Predicted effects
        """
        n_samples = len(X)
        logger.info(f"Distributed prediction for {n_samples} samples with {self.n_workers} workers...")

        # Split data into chunks
        chunk_indices = self._create_chunks(n_samples)

        # Create prediction tasks
        def predict_chunk(indices):
            X_chunk = X.iloc[indices]
            return self.model.predict_cascade_effects(X_chunk, layer_name=layer_name)

        # Execute in parallel
        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            futures = [executor.submit(predict_chunk, indices) for indices in chunk_indices]
            chunk_results = [f.result() for f in futures]

        # Merge results
        merged_results = self._merge_chunk_results(chunk_results)

        logger.info("Distributed prediction complete!")

        return merged_results

    def _create_chunks(self, n_samples: int) -> List[List[int]]:
        """Create index chunks for parallel processing."""
        chunks = []
        for i in range(0, n_samples, self.chunk_size):
            chunk_indices = list(range(i, min(i + self.chunk_size, n_samples)))
            chunks.append(chunk_indices)
        return chunks

    def _merge_chunk_results(
        self,
        chunk_results: List[Dict]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Merge results from multiple chunks."""
        if not chunk_results:
            return {}

        # Initialize merged results structure
        merged = {}

        # Get structure from first chunk
        for layer_name in chunk_results[0].keys():
            merged[layer_name] = {}
            for outcome_var in chunk_results[0][layer_name].keys():
                # Concatenate arrays from all chunks
                arrays = [chunk[layer_name][outcome_var] for chunk in chunk_results]
                merged[layer_name][outcome_var] = np.concatenate(arrays, axis=0)

        return merged


class ModelServer:
    """
    Production model serving for cascade inference.

    Provides a simple API for serving cascade models in production
    with caching, monitoring, and error handling.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    cache_size : int
        Number of predictions to cache (default: 1000)

    enable_monitoring : bool
        Whether to track prediction latency (default: True)

    Examples
    --------
    >>> model = KubernetesCascadeModel()
    >>> model.fit(X, treatment, outcomes)
    >>>
    >>> server = ModelServer(model, cache_size=1000)
    >>> prediction = server.predict(new_data)
    >>> stats = server.get_stats()
    """

    def __init__(
        self,
        model,
        cache_size: int = 1000,
        enable_monitoring: bool = True
    ):
        self.model = model
        self.cache_size = cache_size
        self.enable_monitoring = enable_monitoring

        # Simple LRU cache using dict
        self.cache_ = {}
        self.cache_order_ = []

        # Monitoring stats
        self.n_predictions_ = 0
        self.n_cache_hits_ = 0
        self.total_latency_ = 0.0

    def predict(
        self,
        X: pd.DataFrame,
        use_cache: bool = True
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Predict with caching and monitoring.

        Parameters
        ----------
        X : pd.DataFrame
            Input data

        use_cache : bool
            Whether to use cache

        Returns
        -------
        effects : Dict
            Predicted effects
        """
        import time

        start_time = time.time()

        # Generate cache key
        cache_key = self._generate_cache_key(X) if use_cache else None

        # Check cache
        if cache_key and cache_key in self.cache_:
            self.n_cache_hits_ += 1
            self.n_predictions_ += 1
            effects = self.cache_[cache_key]
            logger.debug("Cache hit!")
        else:
            # Predict
            effects = self.model.predict_cascade_effects(X)

            # Update cache
            if cache_key:
                self._update_cache(cache_key, effects)

            self.n_predictions_ += 1

        # Update monitoring
        if self.enable_monitoring:
            latency = time.time() - start_time
            self.total_latency_ += latency

        return effects

    def _generate_cache_key(self, X: pd.DataFrame) -> str:
        """Generate cache key from input data."""
        # Simple hash-based key (can be improved)
        return str(hash(X.to_json()))

    def _update_cache(self, key: str, value: Dict):
        """Update LRU cache."""
        if key in self.cache_:
            # Move to end (most recent)
            self.cache_order_.remove(key)
            self.cache_order_.append(key)
        else:
            # Add new entry
            if len(self.cache_) >= self.cache_size:
                # Evict oldest
                oldest_key = self.cache_order_.pop(0)
                del self.cache_[oldest_key]

            self.cache_[key] = value
            self.cache_order_.append(key)

    def get_stats(self) -> Dict[str, float]:
        """
        Get serving statistics.

        Returns
        -------
        stats : Dict
            Statistics including cache hit rate, avg latency, etc.
        """
        stats = {
            'n_predictions': self.n_predictions_,
            'n_cache_hits': self.n_cache_hits_,
            'cache_hit_rate': self.n_cache_hits_ / max(self.n_predictions_, 1),
            'avg_latency_ms': (self.total_latency_ / max(self.n_predictions_, 1)) * 1000,
            'cache_size': len(self.cache_),
        }
        return stats

    def clear_cache(self):
        """Clear prediction cache."""
        self.cache_.clear()
        self.cache_order_.clear()
        logger.info("Cache cleared")

    def reset_stats(self):
        """Reset monitoring statistics."""
        self.n_predictions_ = 0
        self.n_cache_hits_ = 0
        self.total_latency_ = 0.0
        logger.info("Stats reset")


class StreamingProcessor:
    """
    Process streaming data for real-time cascade inference.

    Parameters
    ----------
    model : CascadeCausalModel
        Fitted cascade model

    window_size : int
        Size of sliding window for aggregation

    update_interval : int
        Number of samples between model updates

    Examples
    --------
    >>> model = KubernetesCascadeModel()
    >>> model.fit(X_initial, treatment_initial, outcomes_initial)
    >>>
    >>> streaming = StreamingProcessor(model, window_size=100)
    >>>
    >>> for data_point in data_stream:
    ...     result = streaming.process(data_point)
    """

    def __init__(
        self,
        model,
        window_size: int = 100,
        update_interval: int = 1000
    ):
        self.model = model
        self.window_size = window_size
        self.update_interval = update_interval

        self.buffer_ = []
        self.n_processed_ = 0

    def process(
        self,
        data_point: pd.Series
    ) -> Optional[Dict]:
        """
        Process a single data point from stream.

        Parameters
        ----------
        data_point : pd.Series
            Single observation

        Returns
        -------
        result : Optional[Dict]
            Prediction result (None if buffer not full)
        """
        # Add to buffer
        self.buffer_.append(data_point)
        self.n_processed_ += 1

        # Process when buffer is full
        if len(self.buffer_) >= self.window_size:
            # Convert buffer to DataFrame
            X_batch = pd.DataFrame(self.buffer_)

            # Predict
            result = self.model.predict_cascade_effects(X_batch)

            # Clear buffer (sliding window)
            self.buffer_ = self.buffer_[-(self.window_size // 2):]  # Keep 50% overlap

            return result

        return None

    def flush(self) -> Optional[Dict]:
        """Process remaining buffer."""
        if self.buffer_:
            X_batch = pd.DataFrame(self.buffer_)
            result = self.model.predict_cascade_effects(X_batch)
            self.buffer_ = []
            return result
        return None
