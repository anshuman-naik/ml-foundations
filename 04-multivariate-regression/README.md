# Multivariate Linear Regression (From Scratch)

## Overview

This module implements multivariate linear regression using vectorized gradient descent. The focus is on building the algorithm from first principles using NumPy, without relying on high-level libraries.

## Concepts Covered

* Linear regression (multivariate)
* Vectorized implementation using matrix multiplication
* Mean Squared Error (MSE) loss
* Gradient computation using partial derivatives
* Feature scaling (standardization)
* Parameter transformation back to original feature space

## Model Formulation

The hypothesis function is defined as:

y = XW + b

Where:

* X is the feature matrix
* W is the weight vector
* b is the bias term

## Optimization

Gradient descent is used to minimize the MSE loss:

* Weights update using gradient of loss w.r.t W
* Bias update using gradient of loss w.r.t b

## Feature Scaling

Input features are standardized before training to ensure:

* Faster convergence
* Stable gradient updates
* Reduced oscillations during optimization

## Results

* Model converges to near-optimal weights
* Loss decreases smoothly across epochs
* Parameters can be transformed back to original scale

## File Structure

* `multivariate_gradient_descent.py` → core implementation
* `feature_scaling.py` → standardization utilities

## Key Learning

This implementation demonstrates how linear regression scales from a single variable to multiple features using linear algebra, and highlights the importance of feature scaling in optimization.
