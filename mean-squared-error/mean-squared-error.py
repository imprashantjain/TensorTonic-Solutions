import numpy as np

def mean_squared_error(y_pred: list, y_true: list) -> float:
    """
    Returns the error as a float.
    """
    # Write code here
    result=0;
    for i in range(len(y_pred)):
        diff=y_true[i]-y_pred[i];
        result+=diff**2;
    final=result/len(y_pred);
    return final
    
        
    pass