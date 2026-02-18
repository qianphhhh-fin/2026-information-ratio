from abc import ABC, abstractmethod

class BaseMetric(ABC):
    @abstractmethod
    def calculate(self, factor, ret, **kwargs):
        """
        Calculate the metric.
        
        Args:
            factor (np.array): Factor signal.
            ret (np.array): Asset returns (or target variable).
            **kwargs: Additional arguments (e.g. global pool stats).
            
        Returns:
            float: The metric value.
        """
        pass
