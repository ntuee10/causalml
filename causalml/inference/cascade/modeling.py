"""
Advanced modeling capabilities for cascade causal inference.

This module provides enhanced modeling options:
1. Neural network-based learners for highly nonlinear effects
2. Ensemble methods combining multiple base learners
3. Temporal/dynamic models for time-varying effects
4. Bayesian approaches for uncertainty quantification
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
from sklearn.base import BaseEstimator, clone

logger = logging.getLogger(__name__)


class NeuralCausalLearner(BaseEstimator):
    """
    Neural network-based causal learner for nonlinear treatment effects.

    Uses multi-layer perceptrons to model complex, nonlinear relationships
    between treatments, covariates, and outcomes.

    Parameters
    ----------
    hidden_layers : Tuple[int, ...]
        Sizes of hidden layers (default: (100, 50))

    activation : str
        Activation function: 'relu', 'tanh', 'sigmoid' (default: 'relu')

    learning_rate : float
        Learning rate for optimization (default: 0.001)

    max_iter : int
        Maximum number of training iterations (default: 200)

    batch_size : int
        Mini-batch size for SGD (default: 32)

    dropout_rate : float
        Dropout rate for regularization (default: 0.2)

    early_stopping : bool
        Whether to use early stopping (default: True)

    validation_fraction : float
        Fraction of data for validation (default: 0.1)

    random_state : Optional[int]
        Random seed

    Examples
    --------
    >>> from causalml.inference.meta import BaseTLearner
    >>> nn_learner = NeuralCausalLearner(hidden_layers=(128, 64), max_iter=500)
    >>> t_learner = BaseTLearner(learner=nn_learner)
    >>> t_learner.fit(X, treatment, y)
    """

    def __init__(
        self,
        hidden_layers: Tuple[int, ...] = (100, 50),
        activation: str = 'relu',
        learning_rate: float = 0.001,
        max_iter: int = 200,
        batch_size: int = 32,
        dropout_rate: float = 0.2,
        early_stopping: bool = True,
        validation_fraction: float = 0.1,
        random_state: Optional[int] = None
    ):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.random_state = random_state

        self.model_ = None
        self.is_fitted_ = False

    def _check_tensorflow(self):
        """Check if TensorFlow is available."""
        try:
            import tensorflow as tf
            return tf
        except ImportError:
            raise ImportError(
                "TensorFlow is required for NeuralCausalLearner. "
                "Install with: pip install tensorflow"
            )

    def fit(self, X, y, sample_weight=None, **kwargs):
        """
        Fit neural network.

        Parameters
        ----------
        X : array-like
            Features

        y : array-like
            Target

        sample_weight : Optional[array-like]
            Sample weights

        **kwargs : dict
            Additional arguments (ignored for compatibility)

        Returns
        -------
        self : NeuralCausalLearner
            Fitted learner
        """
        tf = self._check_tensorflow()

        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)

        # Build model
        model = tf.keras.Sequential()

        # Input layer
        model.add(tf.keras.layers.Input(shape=(X.shape[1],)))

        # Hidden layers
        for units in self.hidden_layers:
            model.add(tf.keras.layers.Dense(units, activation=self.activation))
            if self.dropout_rate > 0:
                model.add(tf.keras.layers.Dropout(self.dropout_rate))

        # Output layer
        model.add(tf.keras.layers.Dense(1))

        # Compile
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )

        # Callbacks
        callbacks = []
        if self.early_stopping:
            early_stop = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            )
            callbacks.append(early_stop)

        # Train
        history = model.fit(
            X, y,
            batch_size=self.batch_size,
            epochs=self.max_iter,
            validation_split=self.validation_fraction,
            callbacks=callbacks,
            verbose=0,
            sample_weight=sample_weight
        )

        self.model_ = model
        self.history_ = history
        self.is_fitted_ = True

        return self

    def predict(self, X):
        """
        Predict outcomes.

        Parameters
        ----------
        X : array-like
            Features

        Returns
        -------
        y_pred : np.ndarray
            Predictions
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before prediction")

        X = np.asarray(X)
        y_pred = self.model_.predict(X, verbose=0)
        return y_pred.flatten()


class EnsembleCausalLearner(BaseEstimator):
    """
    Ensemble of multiple causal learners for robust estimation.

    Combines predictions from multiple base learners using averaging
    or stacking for improved accuracy and robustness.

    Parameters
    ----------
    base_learners : List[BaseEstimator]
        List of base learners to ensemble

    combination_method : str
        'mean', 'median', or 'stacking' (default: 'mean')

    stacking_meta_learner : Optional[BaseEstimator]
        Meta-learner for stacking (if combination_method='stacking')

    weights : Optional[List[float]]
        Weights for weighted averaging

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    >>> from sklearn.linear_model import Ridge
    >>>
    >>> base_learners = [
    ...     RandomForestRegressor(n_estimators=100),
    ...     GradientBoostingRegressor(n_estimators=100),
    ...     Ridge()
    ... ]
    >>>
    >>> ensemble = EnsembleCausalLearner(base_learners, combination_method='mean')
    >>> ensemble.fit(X, y)
    >>> predictions = ensemble.predict(X_test)
    """

    def __init__(
        self,
        base_learners: List[BaseEstimator],
        combination_method: str = 'mean',
        stacking_meta_learner: Optional[BaseEstimator] = None,
        weights: Optional[List[float]] = None
    ):
        self.base_learners = base_learners
        self.combination_method = combination_method
        self.stacking_meta_learner = stacking_meta_learner
        self.weights = weights

        self.fitted_learners_ = []
        self.is_fitted_ = False

    def fit(self, X, y, sample_weight=None, **kwargs):
        """
        Fit all base learners.

        Parameters
        ----------
        X : array-like
            Features

        y : array-like
            Target

        sample_weight : Optional[array-like]
            Sample weights

        **kwargs : dict
            Additional arguments (e.g., p for propensity scores)
            Ignored for compatibility with causalml interface

        Returns
        -------
        self : EnsembleCausalLearner
            Fitted ensemble
        """
        X = np.asarray(X)
        y = np.asarray(y)

        logger.info(f"Fitting ensemble with {len(self.base_learners)} base learners...")

        self.fitted_learners_ = []

        for i, learner in enumerate(self.base_learners):
            logger.info(f"  Fitting learner {i+1}/{len(self.base_learners)}: {type(learner).__name__}")

            # Clone learner
            learner_clone = clone(learner)

            # Fit with or without sample weights
            if sample_weight is not None and 'sample_weight' in learner_clone.fit.__code__.co_varnames:
                learner_clone.fit(X, y, sample_weight=sample_weight)
            else:
                learner_clone.fit(X, y)

            self.fitted_learners_.append(learner_clone)

        # Fit meta-learner for stacking
        if self.combination_method == 'stacking':
            if self.stacking_meta_learner is None:
                from sklearn.linear_model import Ridge
                self.stacking_meta_learner = Ridge()

            # Create meta-features (out-of-fold predictions)
            meta_features = self._create_meta_features(X, y)

            self.stacking_meta_learner.fit(meta_features, y)

        self.is_fitted_ = True
        logger.info("Ensemble fitting complete!")

        return self

    def predict(self, X):
        """
        Predict using ensemble.

        Parameters
        ----------
        X : array-like
            Features

        Returns
        -------
        y_pred : np.ndarray
            Ensemble predictions
        """
        if not self.is_fitted_:
            raise RuntimeError("Ensemble must be fitted before prediction")

        X = np.asarray(X)

        # Get predictions from all base learners
        predictions = np.array([learner.predict(X) for learner in self.fitted_learners_])

        # Combine predictions
        if self.combination_method == 'mean':
            if self.weights:
                weights = np.array(self.weights).reshape(-1, 1)
                y_pred = np.average(predictions, axis=0, weights=weights.flatten())
            else:
                y_pred = np.mean(predictions, axis=0)

        elif self.combination_method == 'median':
            y_pred = np.median(predictions, axis=0)

        elif self.combination_method == 'stacking':
            # Use meta-learner
            meta_features = predictions.T
            y_pred = self.stacking_meta_learner.predict(meta_features)

        else:
            raise ValueError(f"Unknown combination method: {self.combination_method}")

        return y_pred

    def _create_meta_features(self, X, y):
        """Create meta-features using cross-validation."""
        from sklearn.model_selection import KFold

        n_samples = len(X)
        n_learners = len(self.base_learners)

        meta_features = np.zeros((n_samples, n_learners))

        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]

            for learner_idx, learner in enumerate(self.base_learners):
                learner_clone = clone(learner)
                learner_clone.fit(X_train, y_train)
                meta_features[val_idx, learner_idx] = learner_clone.predict(X_val)

        return meta_features


class TemporalCausalModel:
    """
    Temporal/dynamic causal model for time-varying treatment effects.

    Models how treatment effects change over time, useful for:
    - Delayed effects
    - Time-varying confounding
    - Dynamic treatment regimes

    Parameters
    ----------
    base_learner : BaseEstimator
        Base learner for each time period

    time_windows : List[int]
        Time windows for aggregation (in time units)

    decay_factor : float
        Exponential decay for past time periods (default: 0.9)

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> temporal_model = TemporalCausalModel(
    ...     base_learner=RandomForestRegressor(),
    ...     time_windows=[1, 7, 30]  # Daily, weekly, monthly
    ... )
    >>> temporal_model.fit(X_time, treatment_time, y_time, timestamps)
    """

    def __init__(
        self,
        base_learner: BaseEstimator,
        time_windows: List[int] = [1, 7, 30],
        decay_factor: float = 0.9
    ):
        self.base_learner = base_learner
        self.time_windows = time_windows
        self.decay_factor = decay_factor

        self.models_ = {}
        self.is_fitted_ = False

    def fit(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        y: np.ndarray,
        timestamps: pd.Series
    ):
        """
        Fit temporal causal model.

        Parameters
        ----------
        X : pd.DataFrame
            Features

        treatment : np.ndarray
            Treatment assignments

        y : np.ndarray
            Outcomes

        timestamps : pd.Series
            Timestamps for each observation

        Returns
        -------
        self : TemporalCausalModel
            Fitted model
        """
        # Create time-aggregated features
        X_temporal = self._create_temporal_features(X, timestamps)

        # Fit model for each time window
        for window in self.time_windows:
            logger.info(f"Fitting model for time window: {window}")

            # Filter data for this window
            # (simplified - in practice would aggregate)

            model = clone(self.base_learner)
            model.fit(X_temporal, y)

            self.models_[window] = model

        self.is_fitted_ = True
        return self

    def _create_temporal_features(
        self,
        X: pd.DataFrame,
        timestamps: pd.Series
    ) -> pd.DataFrame:
        """Create temporal aggregated features."""
        # Add time-based features
        X_temporal = X.copy()

        if timestamps is not None:
            timestamps = pd.to_datetime(timestamps)
            X_temporal['hour'] = timestamps.dt.hour
            X_temporal['day_of_week'] = timestamps.dt.dayofweek
            X_temporal['day_of_month'] = timestamps.dt.day
            X_temporal['month'] = timestamps.dt.month

        return X_temporal

    def predict(
        self,
        X: pd.DataFrame,
        timestamps: Optional[pd.Series] = None,
        time_window: Optional[int] = None
    ) -> np.ndarray:
        """
        Predict with temporal model.

        Parameters
        ----------
        X : pd.DataFrame
            Features

        timestamps : Optional[pd.Series]
            Timestamps

        time_window : Optional[int]
            Specific time window to use (if None, uses ensemble)

        Returns
        -------
        y_pred : np.ndarray
            Predictions
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        X_temporal = self._create_temporal_features(X, timestamps)

        if time_window and time_window in self.models_:
            # Use specific time window
            return self.models_[time_window].predict(X_temporal)
        else:
            # Ensemble across time windows
            predictions = []
            weights = []

            for window, model in self.models_.items():
                pred = model.predict(X_temporal)
                predictions.append(pred)
                # Weight by decay factor (more recent = higher weight)
                weight = self.decay_factor ** (max(self.time_windows) - window)
                weights.append(weight)

            predictions = np.array(predictions)
            weights = np.array(weights) / np.sum(weights)

            y_pred = np.average(predictions, axis=0, weights=weights)
            return y_pred


class BayesianCausalLearner(BaseEstimator):
    """
    Bayesian causal learner for uncertainty quantification.

    Provides probabilistic predictions with uncertainty estimates
    using Bayesian inference.

    Parameters
    ----------
    prior_variance : float
        Prior variance for parameters (default: 1.0)

    likelihood_variance : float
        Likelihood variance (default: 1.0)

    n_samples : int
        Number of posterior samples (default: 1000)

    random_state : Optional[int]
        Random seed

    Examples
    --------
    >>> bayesian_learner = BayesianCausalLearner(n_samples=2000)
    >>> bayesian_learner.fit(X, y)
    >>> y_pred, y_std = bayesian_learner.predict(X_test, return_std=True)
    """

    def __init__(
        self,
        prior_variance: float = 1.0,
        likelihood_variance: float = 1.0,
        n_samples: int = 1000,
        random_state: Optional[int] = None
    ):
        self.prior_variance = prior_variance
        self.likelihood_variance = likelihood_variance
        self.n_samples = n_samples
        self.random_state = random_state

        self.posterior_samples_ = None
        self.is_fitted_ = False

    def fit(self, X, y, **kwargs):
        """
        Fit Bayesian model using linear regression (simplified).

        In practice, would use MCMC or variational inference.

        Parameters
        ----------
        X : array-like
            Features

        y : array-like
            Target

        **kwargs : dict
            Additional arguments (ignored for compatibility)

        Returns
        -------
        self : BayesianCausalLearner
            Fitted learner
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if self.random_state:
            np.random.seed(self.random_state)

        # Add intercept
        X_aug = np.column_stack([np.ones(len(X)), X]).astype(np.float64)

        # Compute posterior (closed-form for linear Gaussian)
        prior_precision = (np.eye(X_aug.shape[1]) / self.prior_variance).astype(np.float64)
        likelihood_precision = (X_aug.T @ X_aug / self.likelihood_variance).astype(np.float64)

        posterior_precision = (prior_precision + likelihood_precision).astype(np.float64)
        posterior_covariance = np.linalg.inv(posterior_precision)

        posterior_mean = posterior_covariance @ (X_aug.T @ y / self.likelihood_variance)

        # Sample from posterior
        self.posterior_samples_ = np.random.multivariate_normal(
            posterior_mean,
            posterior_covariance,
            size=self.n_samples
        )

        self.is_fitted_ = True
        return self

    def predict(self, X, return_std=False):
        """
        Predict with uncertainty.

        Parameters
        ----------
        X : array-like
            Features

        return_std : bool
            Whether to return standard deviation

        Returns
        -------
        y_pred : np.ndarray
            Predictions

        y_std : np.ndarray (if return_std=True)
            Standard deviations
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        X = np.asarray(X, dtype=np.float64)
        X_aug = np.column_stack([np.ones(len(X)), X]).astype(np.float64)

        # Predict using all posterior samples
        predictions = (X_aug @ self.posterior_samples_.T).astype(np.float64)

        y_pred = np.mean(predictions, axis=1).astype(np.float64)

        if return_std:
            y_std = np.std(predictions, axis=1).astype(np.float64)
            return y_pred, y_std
        else:
            return y_pred

    def predict_quantiles(
        self,
        X,
        quantiles: List[float] = [0.05, 0.5, 0.95]
    ) -> Dict[float, np.ndarray]:
        """
        Predict quantiles for uncertainty intervals.

        Parameters
        ----------
        X : array-like
            Features

        quantiles : List[float]
            Quantiles to compute

        Returns
        -------
        quantile_predictions : Dict[float, np.ndarray]
            Predictions at each quantile
        """
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted first")

        X = np.asarray(X)
        X_aug = np.column_stack([np.ones(len(X)), X])

        predictions = X_aug @ self.posterior_samples_.T

        quantile_predictions = {}
        for q in quantiles:
            quantile_predictions[q] = np.quantile(predictions, q, axis=1)

        return quantile_predictions
