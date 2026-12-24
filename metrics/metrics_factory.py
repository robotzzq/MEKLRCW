from metrics.anatomy import DiceMetric
from metrics.intensity import MSEMetric
from metrics.register import RegisterMetric


def get_metric(metric_type, **kwargs):
    """
    Factory function to create a network based on the name provided.
    """
    if metric_type == "DiceMetric":
        metric = DiceMetric(**kwargs)
    elif metric_type == "MSEMetric":
        metric = MSEMetric(**kwargs)
    elif metric_type == "RegisterMetric":
        metric = RegisterMetric(**kwargs)
    else:
        raise ValueError(f"Metric {metric_type} is not supported.")

    return metric
