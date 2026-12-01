import math

def ReLU(x):
    return max(0, x)

def ReLU_derivative(x):
    if x > 0:
        return 1
    else if x <= 0:
        return 0
