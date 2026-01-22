"""
Model Evaluation and Metrics Module
Handles performance evaluation, metrics calculation, and visualization
"""

import numpy as np
import logging
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class ClassificationMetrics:
    """Evaluation metrics for classification models"""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                          y_pred_proba: np.ndarray = None) -> Dict:
        """
        Calculate classification metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # ROC-AUC (for binary/multiclass)
        if y_pred_proba is not None and len(np.unique(y_true)) <= 2:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            except Exception as e:
                logger.warning(f"Could not calculate ROC-AUC: {e}")
        
        return metrics
    
    @staticmethod
    def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         class_names: List[str] = None) -> Dict[str, Dict]:
        """
        Calculate per-class metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            class_names: List of class names
            
        Returns:
            Dictionary of per-class metrics
        """
        report = classification_report(
            y_true, y_pred,
            output_dict=True,
            target_names=class_names,
            zero_division=0
        )
        
        return report
    
    @staticmethod
    def confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray,
                             class_names: List[str] = None) -> Dict:
        """
        Generate confusion matrix
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            class_names: List of class names
            
        Returns:
            Confusion matrix as dictionary
        """
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'matrix': cm,
            'class_names': class_names if class_names else list(range(len(cm)))
        }


class DetectionMetrics:
    """Evaluation metrics for object detection models"""
    
    @staticmethod
    def calculate_iou(box1: Tuple, box2: Tuple) -> float:
        """
        Calculate Intersection over Union (IoU)
        
        Args:
            box1: Bounding box [x1, y1, x2, y2]
            box2: Bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value (0-1)
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union area
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = box1_area + box2_area - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    @staticmethod
    def calculate_ap(precisions: List[float], recalls: List[float]) -> float:
        """
        Calculate Average Precision (AP)
        
        Args:
            precisions: List of precision values
            recalls: List of recall values
            
        Returns:
            Average Precision value
        """
        if len(precisions) == 0:
            return 0.0
        
        # Sort by recall
        sorted_indices = np.argsort(recalls)
        precisions = np.array(precisions)[sorted_indices]
        recalls = np.array(recalls)[sorted_indices]
        
        # Calculate AP as area under precision-recall curve
        ap = 0.0
        for i in range(len(recalls) - 1):
            ap += (recalls[i + 1] - recalls[i]) * precisions[i]
        
        return ap
    
    @staticmethod
    def calculate_map(class_aps: Dict[str, float]) -> float:
        """
        Calculate mean Average Precision (mAP)
        
        Args:
            class_aps: Dictionary of class-wise AP values
            
        Returns:
            Mean Average Precision
        """
        if len(class_aps) == 0:
            return 0.0
        
        return np.mean(list(class_aps.values()))


class ModelComparison:
    """Compare multiple models"""
    
    @staticmethod
    def compare_classification_models(models_results: Dict[str, Dict]) -> Dict:
        """
        Compare multiple classification models
        
        Args:
            models_results: Dictionary of model results
                Example: {
                    'vgg16': {'accuracy': 0.82, 'precision': 0.81, ...},
                    'resnet50': {'accuracy': 0.87, ...}
                }
        
        Returns:
            Comparison summary
        """
        comparison = {
            'models': list(models_results.keys()),
            'accuracy': {},
            'precision': {},
            'recall': {},
            'f1_score': {},
            'inference_time': {},
            'model_size': {}
        }
        
        for model_name, results in models_results.items():
            comparison['accuracy'][model_name] = results.get('accuracy', 0)
            comparison['precision'][model_name] = results.get('precision', 0)
            comparison['recall'][model_name] = results.get('recall', 0)
            comparison['f1_score'][model_name] = results.get('f1_score', 0)
            comparison['inference_time'][model_name] = results.get('inference_time', 0)
            comparison['model_size'][model_name] = results.get('model_size', 0)
        
        return comparison
    
    @staticmethod
    def get_best_model(models_results: Dict[str, Dict], metric: str = 'accuracy') -> str:
        """
        Get best model based on metric
        
        Args:
            models_results: Dictionary of model results
            metric: Metric to compare (accuracy, f1_score, etc.)
            
        Returns:
            Name of best model
        """
        best_model = None
        best_value = -np.inf
        
        for model_name, results in models_results.items():
            value = results.get(metric, -np.inf)
            if value > best_value:
                best_value = value
                best_model = model_name
        
        return best_model
    
    @staticmethod
    def get_ranking(models_results: Dict[str, Dict], metric: str = 'accuracy') -> List[Tuple]:
        """
        Rank models by metric
        
        Args:
            models_results: Dictionary of model results
            metric: Metric to rank by
            
        Returns:
            List of (model_name, score) tuples sorted by score
        """
        rankings = []
        
        for model_name, results in models_results.items():
            score = results.get(metric, 0)
            rankings.append((model_name, score))
        
        # Sort by score (descending)
        rankings.sort(key=lambda x: x[1], reverse=True)
        
        return rankings


class PerformanceAnalyzer:
    """Analyze and visualize model performance"""
    
    @staticmethod
    def create_confusion_matrix_plot(cm: np.ndarray, class_names: List[str],
                                     save_path: str = None):
        """
        Create confusion matrix heatmap
        
        Args:
            cm: Confusion matrix
            class_names: List of class names
            save_path: Path to save figure
        """
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        return plt
    
    @staticmethod
    def create_comparison_plot(models_results: Dict[str, Dict], metric: str = 'accuracy',
                               save_path: str = None):
        """
        Create model comparison bar plot
        
        Args:
            models_results: Dictionary of model results
            metric: Metric to plot
            save_path: Path to save figure
        """
        models = list(models_results.keys())
        values = [models_results[m].get(metric, 0) for m in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'])
        plt.ylabel(metric.capitalize())
        plt.title(f'Model Comparison - {metric.capitalize()}')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison plot saved to {save_path}")
        
        return plt


# Example usage and testing
if __name__ == "__main__":
    # Test metrics calculation
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 1, 2])
    
    metrics = ClassificationMetrics.calculate_metrics(y_true, y_pred)
    print("Metrics:", metrics)
    
    # Test IoU calculation
    box1 = (0, 0, 100, 100)
    box2 = (50, 50, 150, 150)
    iou = DetectionMetrics.calculate_iou(box1, box2)
    print(f"IoU: {iou:.3f}")
