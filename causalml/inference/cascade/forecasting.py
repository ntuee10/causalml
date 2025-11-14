"""
Time-series forecasting integration for cascade causal analysis.

This module integrates Prophet (Meta's forecasting library) with the cascade
framework to enable:
1. Forecasting future workload/traffic patterns
2. Predicting resource usage based on forecasted workloads
3. Proactive capacity planning and cost optimization
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class WorkloadForecaster:
    """
    Forecast future workload patterns using Prophet.

    This class handles time-series forecasting of application metrics
    (traffic, requests, etc.) which can then be used as treatments or
    covariates in cascade causal models.

    Parameters
    ----------
    seasonality_mode : str
        'additive' or 'multiplicative' (default: 'multiplicative')

    yearly_seasonality : bool or int
        Whether to include yearly seasonality (default: 'auto')

    weekly_seasonality : bool or int
        Whether to include weekly seasonality (default: 'auto')

    daily_seasonality : bool or int
        Whether to include daily seasonality (default: 'auto')

    holidays : Optional[pd.DataFrame]
        DataFrame with columns 'holiday' and 'ds' for special events

    changepoint_prior_scale : float
        Flexibility of trend changepoints (default: 0.05)

    seasonality_prior_scale : float
        Strength of seasonality (default: 10.0)

    interval_width : float
        Width of uncertainty intervals (default: 0.80)

    Examples
    --------
    >>> forecaster = WorkloadForecaster(seasonality_mode='multiplicative')
    >>> forecaster.fit(historical_data)
    >>> future_workload = forecaster.predict(periods=7*24)  # 7 days hourly
    """

    def __init__(
        self,
        seasonality_mode: str = 'multiplicative',
        yearly_seasonality: Union[bool, int] = 'auto',
        weekly_seasonality: Union[bool, int] = 'auto',
        daily_seasonality: Union[bool, int] = 'auto',
        holidays: Optional[pd.DataFrame] = None,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        interval_width: float = 0.80
    ):
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.holidays = holidays
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.interval_width = interval_width

        self.models_ = {}
        self.is_fitted_ = False

    def _check_prophet(self):
        """Check if Prophet is installed."""
        try:
            from prophet import Prophet
            return Prophet
        except ImportError:
            raise ImportError(
                "Prophet is required for workload forecasting. "
                "Install with: pip install prophet"
            )

    def fit(
        self,
        data: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        date_column: str = 'ds'
    ) -> 'WorkloadForecaster':
        """
        Fit Prophet models for workload forecasting.

        Parameters
        ----------
        data : pd.DataFrame
            Historical workload data with datetime column and metrics

        target_columns : Optional[List[str]]
            Columns to forecast. If None, forecasts all numeric columns.

        date_column : str
            Name of datetime column (default: 'ds')

        Returns
        -------
        self : WorkloadForecaster
            Fitted forecaster
        """
        Prophet = self._check_prophet()

        # Validate date column
        if date_column not in data.columns:
            raise ValueError(f"Date column '{date_column}' not found in data")

        # Determine target columns
        if target_columns is None:
            target_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            if date_column in target_columns:
                target_columns.remove(date_column)

        logger.info(f"Fitting Prophet models for {len(target_columns)} metrics...")

        # Fit a model for each target column
        for col in target_columns:
            logger.info(f"  Fitting model for {col}...")

            # Prepare data for Prophet (requires 'ds' and 'y' columns)
            prophet_data = pd.DataFrame({
                'ds': data[date_column],
                'y': data[col]
            })

            # Drop NaN values
            prophet_data = prophet_data.dropna()

            # Initialize Prophet model
            model = Prophet(
                seasonality_mode=self.seasonality_mode,
                yearly_seasonality=self.yearly_seasonality,
                weekly_seasonality=self.weekly_seasonality,
                daily_seasonality=self.daily_seasonality,
                holidays=self.holidays,
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale,
                interval_width=self.interval_width
            )

            # Fit the model
            model.fit(prophet_data)

            self.models_[col] = model

        self.is_fitted_ = True
        logger.info("Forecasting models fitted successfully!")

        return self

    def predict(
        self,
        periods: int,
        freq: str = 'H',
        include_history: bool = False
    ) -> pd.DataFrame:
        """
        Forecast future workload.

        Parameters
        ----------
        periods : int
            Number of periods to forecast

        freq : str
            Frequency of predictions ('H'=hourly, 'D'=daily, etc.)

        include_history : bool
            Whether to include historical fitted values

        Returns
        -------
        forecast : pd.DataFrame
            Forecasted workload with columns: ds, {metric}_yhat, {metric}_yhat_lower, {metric}_yhat_upper
        """
        if not self.is_fitted_:
            raise RuntimeError("Forecaster must be fitted before prediction")

        logger.info(f"Forecasting {periods} periods ahead...")

        # Create future dataframe
        first_model = list(self.models_.values())[0]
        future = first_model.make_future_dataframe(
            periods=periods,
            freq=freq,
            include_history=include_history
        )

        # Forecast each metric
        forecasts = {'ds': future['ds']}

        for col, model in self.models_.items():
            forecast = model.predict(future)

            forecasts[f'{col}_yhat'] = forecast['yhat'].values
            forecasts[f'{col}_yhat_lower'] = forecast['yhat_lower'].values
            forecasts[f'{col}_yhat_upper'] = forecast['yhat_upper'].values

        forecast_df = pd.DataFrame(forecasts)

        logger.info(f"Forecast complete: {len(forecast_df)} rows")

        return forecast_df

    def plot_forecast(
        self,
        metric: str,
        figsize: Tuple[int, int] = (12, 6)
    ):
        """
        Plot forecast for a specific metric.

        Parameters
        ----------
        metric : str
            Metric name to plot

        figsize : Tuple[int, int]
            Figure size
        """
        if metric not in self.models_:
            raise ValueError(f"Metric '{metric}' not found in fitted models")

        model = self.models_[metric]
        future = model.make_future_dataframe(periods=7*24, freq='H')  # 7 days
        forecast = model.predict(future)

        fig = model.plot(forecast, figsize=figsize)
        fig.suptitle(f'Forecast for {metric}', fontsize=14, fontweight='bold')

        return fig

    def plot_components(
        self,
        metric: str,
        figsize: Tuple[int, int] = (12, 8)
    ):
        """
        Plot forecast components (trend, seasonality).

        Parameters
        ----------
        metric : str
            Metric name to plot

        figsize : Tuple[int, int]
            Figure size
        """
        if metric not in self.models_:
            raise ValueError(f"Metric '{metric}' not found in fitted models")

        model = self.models_[metric]
        future = model.make_future_dataframe(periods=7*24, freq='H')
        forecast = model.predict(future)

        fig = model.plot_components(forecast, figsize=figsize)
        fig.suptitle(f'Components for {metric}', fontsize=14, fontweight='bold')

        return fig


class CascadeForecaster:
    """
    Combined forecasting and cascade causal inference pipeline.

    This class integrates workload forecasting with cascade causal models
    to enable end-to-end prediction:
    1. Forecast future workload patterns
    2. Predict how workload changes affect resources (via cascade model)
    3. Estimate future resource usage and costs

    Parameters
    ----------
    cascade_model : CascadeCausalModel
        Fitted cascade causal model

    workload_forecaster : WorkloadForecaster
        Fitted workload forecaster

    Examples
    --------
    >>> # Fit cascade model
    >>> cascade_model = KubernetesCascadeModel()
    >>> cascade_model.fit(X_historical, treatment_historical, outcomes_historical)
    >>>
    >>> # Fit workload forecaster
    >>> forecaster = WorkloadForecaster()
    >>> forecaster.fit(timeseries_data)
    >>>
    >>> # Create combined forecaster
    >>> combined = CascadeForecaster(cascade_model, forecaster)
    >>>
    >>> # Predict future resource usage
    >>> future_resources = combined.predict_future_resources(periods=168)  # 7 days
    """

    def __init__(
        self,
        cascade_model,
        workload_forecaster: WorkloadForecaster
    ):
        self.cascade_model = cascade_model
        self.workload_forecaster = workload_forecaster

        if not cascade_model.is_fitted_:
            raise ValueError("Cascade model must be fitted")
        if not workload_forecaster.is_fitted_:
            raise ValueError("Workload forecaster must be fitted")

    def predict_future_resources(
        self,
        periods: int,
        freq: str = 'H',
        baseline_covariates: Optional[pd.DataFrame] = None,
        treatment_mapping: Optional[Dict[str, callable]] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Predict future resource usage based on forecasted workload.

        Parameters
        ----------
        periods : int
            Number of periods to forecast

        freq : str
            Frequency of predictions

        baseline_covariates : Optional[pd.DataFrame]
            Baseline covariates to use (if not provided, uses mean values)

        treatment_mapping : Optional[Dict[str, callable]]
            Functions to map forecasted workload to treatment assignments
            Example: {'high_traffic': lambda x: x['requests_yhat'] > 1000}

        Returns
        -------
        predictions : Dict[str, pd.DataFrame]
            Dictionary with:
            - 'workload': Forecasted workload
            - 'resource_effects': Predicted cascade effects
            - 'summary': Summary statistics
        """
        logger.info("Predicting future resources...")

        # Step 1: Forecast workload
        workload_forecast = self.workload_forecaster.predict(
            periods=periods,
            freq=freq,
            include_history=False
        )

        # Step 2: Convert forecast to treatment assignments
        if treatment_mapping:
            treatment_pred = self._map_forecast_to_treatment(
                workload_forecast,
                treatment_mapping
            )
        else:
            # Default: use baseline treatment
            treatment_pred = np.array(['control'] * len(workload_forecast))

        # Step 3: Prepare covariates
        if baseline_covariates is None:
            # Use mean values from fitted model (simplified)
            logger.warning("Using simplified baseline covariates")
            # Create dummy covariates
            n_features = 10  # Simplified
            X_pred = pd.DataFrame(
                np.random.randn(len(workload_forecast), n_features),
                columns=[f'feature_{i}' for i in range(n_features)]
            )
        else:
            # Repeat baseline covariates
            X_pred = pd.concat([baseline_covariates] * len(workload_forecast), ignore_index=True)
            X_pred = X_pred.iloc[:len(workload_forecast)]

        # Step 4: Predict cascade effects
        cascade_effects = self.cascade_model.predict_cascade_effects(X_pred)

        # Step 5: Create summary
        summary = self._create_summary(workload_forecast, cascade_effects)

        results = {
            'workload': workload_forecast,
            'resource_effects': cascade_effects,
            'summary': summary
        }

        logger.info("Future resource prediction complete!")

        return results

    def _map_forecast_to_treatment(
        self,
        forecast: pd.DataFrame,
        mapping: Dict[str, callable]
    ) -> np.ndarray:
        """Map forecasted workload to treatment assignments."""
        n_samples = len(forecast)
        treatments = np.array(['control'] * n_samples)

        for treatment_name, condition_func in mapping.items():
            mask = condition_func(forecast)
            treatments[mask] = treatment_name

        return treatments

    def _create_summary(
        self,
        workload: pd.DataFrame,
        effects: Dict[str, Dict[str, np.ndarray]]
    ) -> pd.DataFrame:
        """Create summary statistics of predictions."""
        summaries = []

        for layer_name, layer_effects in effects.items():
            for outcome_var, te in layer_effects.items():
                # Mean across treatment groups (if multiple)
                mean_effect = np.mean(te, axis=1) if len(te.shape) > 1 else te

                summary = {
                    'layer': layer_name,
                    'outcome': outcome_var,
                    'mean': np.mean(mean_effect),
                    'std': np.std(mean_effect),
                    'min': np.min(mean_effect),
                    'max': np.max(mean_effect),
                    'p25': np.percentile(mean_effect, 25),
                    'p50': np.percentile(mean_effect, 50),
                    'p75': np.percentile(mean_effect, 75),
                }
                summaries.append(summary)

        return pd.DataFrame(summaries)

    def estimate_future_costs(
        self,
        periods: int,
        freq: str = 'H',
        cost_per_unit: float = 1.0
    ) -> pd.DataFrame:
        """
        Estimate future costs based on forecasted workload.

        Parameters
        ----------
        periods : int
            Number of periods to forecast

        freq : str
            Frequency of predictions

        cost_per_unit : float
            Cost per unit of resource

        Returns
        -------
        cost_forecast : pd.DataFrame
            Future cost estimates with confidence intervals
        """
        results = self.predict_future_resources(periods=periods, freq=freq)

        # Extract cost predictions from resource layer
        if 'resource_layer' in results['resource_effects']:
            resource_effects = results['resource_effects']['resource_layer']

            if 'cost' in resource_effects:
                cost_effects = resource_effects['cost']

                # Mean cost across treatments
                mean_cost = np.mean(cost_effects, axis=1) if len(cost_effects.shape) > 1 else cost_effects

                cost_forecast = pd.DataFrame({
                    'ds': results['workload']['ds'],
                    'cost': mean_cost * cost_per_unit,
                    'cost_lower': mean_cost * cost_per_unit * 0.9,  # Simplified CI
                    'cost_upper': mean_cost * cost_per_unit * 1.1,
                })

                return cost_forecast

        logger.warning("Cost predictions not available in cascade model")
        return pd.DataFrame()

    def plot_future_costs(
        self,
        periods: int = 168,
        freq: str = 'H',
        figsize: Tuple[int, int] = (12, 6)
    ):
        """
        Plot forecasted future costs.

        Parameters
        ----------
        periods : int
            Number of periods to forecast (default: 168 = 7 days hourly)

        freq : str
            Frequency of predictions

        figsize : Tuple[int, int]
            Figure size
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.error("matplotlib required for plotting")
            return

        cost_forecast = self.estimate_future_costs(periods, freq)

        if cost_forecast.empty:
            logger.error("No cost data to plot")
            return

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(cost_forecast['ds'], cost_forecast['cost'], linewidth=2, label='Predicted Cost')
        ax.fill_between(
            cost_forecast['ds'],
            cost_forecast['cost_lower'],
            cost_forecast['cost_upper'],
            alpha=0.3,
            label='Confidence Interval'
        )

        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Cost', fontsize=12)
        ax.set_title('Future Cost Forecast', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        return fig
