# Activation Functions

This section is dedicated to explaining the most commonly used activation functions in DNNs and why we use them in the first place.

## *Why are they necessary?*

## *Most commonly used functions*

### *The softmax function*

The output values of a neural network might be difficult to interpret, so they must be converted into a probability distribution between 0 and 1. We do so by using the softmax function:

The formula for the softmax function is:

$$
softmax(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}} \quad \text{for } i = 1, \dots, K 
$$

Where $z$ is a vector of K input scores $z = (z_1, z_2, \dots, z_k)$ and $e$ is Euler's number.

The function works in two steps:
1. **Exponentiation:** turns negative or large scores into positive numbers and widens gaps between higher and lower scores.
2. **Normalization:** divides each exponentiated the normalization factor, which is the sum of all exponentiated values, so that sum of all elements of $z$ results in 1.

Why don't we use the actual values and calculate the percentage this way:

$$
\frac{z_i}{\sum_{j=1}^{K} z_j} \quad \text{for } i = 1, \dots, K $$
### *ReLU*

### *GeLU*

### *Sigmoid*