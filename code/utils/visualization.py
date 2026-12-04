import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrix(confusion_matrix, class_names, normalize=True, title='Confusion matrix', cmap=plt.cm.Blues):
    """
    Plot a confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix to plot
        class_names: List of class names
        normalize: Whether to normalize the confusion matrix
        title: Plot title
        cmap: Color map
        
    Returns:
        Figure and axes objects
    """
    if normalize:
        confusion_matrix = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(10, 8))
    plt.imshow(confusion_matrix, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Add text annotations to each cell
    thresh = confusion_matrix.max() / 2.
    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            plt.text(j, i, format(confusion_matrix[i, j], fmt),
                     ha="center", va="center",
                     color="white" if confusion_matrix[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    
    return plt.gcf(), plt.gca()
