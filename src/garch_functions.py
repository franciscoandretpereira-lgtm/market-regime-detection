import numpy as np
from scipy.special import gammaln

def calculate_backcast(residuals, lam=0.94):
    residuals = np.asarray(residuals, dtype=float)

    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError('Residuals must be a non-empty 1D array.')

    if not np.all(np.isfinite(residuals)):
        raise ValueError('Residuals must contain only finite values.')

    if not 0 < lam < 1:
        raise ValueError('Lambda must be between 0 and 1.')

    n = min(75, len(residuals))

    weights = lam ** np.arange(n)
    weights = weights / weights.sum()

    backcast = np.sum(
        weights * residuals[:n] ** 2,
    )

    return backcast

def calculate_conditional_variance(
    residuals,
    omega,
    alpha_negative,
    alpha_positive,
    beta,
    initialization='backcast'
):
    residuals = np.asarray(residuals, dtype=float)

    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError('Residuals must be a non-empty 1D array.')

    if not np.all(np.isfinite(residuals)):
        raise ValueError('Residuals must contain only finite values.')

    parameters = {
        'omega': omega,
        'alpha_negative': alpha_negative,
        'alpha_positive': alpha_positive,
        'beta': beta,
    }

    if not all(np.isfinite(value) for value in parameters.values()):
        raise ValueError('All parameters must be finite.')

    if omega <= 0:
        raise ValueError('Omega must be positive.')

    if any(
        value < 0
        for value in [alpha_negative, alpha_positive, beta]
    ):
        raise ValueError('ARCH and GARCH coefficients must be non-negative.')

    n = len(residuals)
    variance = np.zeros(n)

    if initialization == 'sample_variance':
        variance[0] = np.var(residuals)

    elif initialization == 'backcast':
        variance[0] = calculate_backcast(residuals)

    else:
        raise ValueError('Unknown initialization method.')
    

    for t in range(1, n):
        previous_residual = residuals[t - 1]

        if previous_residual < 0:
            shock_effect = alpha_negative * previous_residual ** 2
        else:
            shock_effect = alpha_positive * previous_residual ** 2

        variance[t] = (
            omega
            + shock_effect
            + beta * variance[t - 1]
        )


    return variance

def student_t_loglikelihood(residuals, variance, nu):
    residuals = np.asarray(residuals, dtype=float)
    variance = np.asarray(variance, dtype=float)

    if residuals.ndim != 1 or len(residuals) == 0:
        raise ValueError('Residuals must be a non-empty 1D array.')

    if variance.ndim != 1 or len(variance) != len(residuals):
        raise ValueError('Variance must be a 1D array matching residuals.')

    if not np.all(np.isfinite(residuals)):
        raise ValueError('Residuals must contain only finite values.')

    if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError('Variance must contain only positive finite values.')

    if not np.isfinite(nu) or nu <= 2:
        raise ValueError('Degrees of freedom must be greater than 2.')

    # Calculate the log-likelihood under a variance-standardised Student-t distribution.
    # The standard Student-t distribution has variance nu / (nu - 2).
    # The (nu - 2) adjustment ensures that the conditional variance
    # of the residuals is equal to the GARCH variance estimate.

    log_likelihood = (
        gammaln((nu + 1) / 2)
        - gammaln(nu / 2)
        - 0.5 * np.log((nu - 2) * np.pi * variance)
        - ((nu + 1) / 2) * np.log(
            1 + residuals ** 2 / ((nu - 2) * variance)
        )
    )

    return np.sum(log_likelihood)

def negative_loglikelihood(params, returns, initialization='backcast'):
    returns = np.asarray(returns, dtype=float)
    params = np.asarray(params, dtype=float)

    if returns.ndim != 1 or len(returns) < 3:
        raise ValueError('Returns must be a 1D array with at least 3 observations.')

    if not np.all(np.isfinite(returns)):
        raise ValueError('Returns must contain only finite values.')

    if params.shape != (7,) or not np.all(np.isfinite(params)):
        raise ValueError('Parameters must be a finite array of 7 values.')

    # Unpack parameters
    c, phi, omega, alpha_negative, alpha_positive, beta, nu = params

    # AR(1) conditional mean
    conditional_mean = c + phi * returns[:-1]

    # Calculate residuals
    residuals = returns[1:] - conditional_mean

    # Calculate conditional variance
    variance = calculate_conditional_variance(
        residuals,
        omega,
        alpha_negative,
        alpha_positive,
        beta,
        initialization
    )

    # Calculate Student-t log-likelihood
    loglikelihood = student_t_loglikelihood(
        residuals,
        variance,
        nu,
    )

    return -loglikelihood

def restricted_negative_loglikelihood(params, returns):
    # Unpack restricted parameter vector
    c, phi, omega, alpha, beta, nu = params

    # Construct unrestricted parameter vector
    # Impose the restriction alpha_negative = alpha_positive
    unrestricted_params = [
        c,
        phi,
        omega,
        alpha,
        alpha,
        beta,
        nu,
    ]

    return negative_loglikelihood(
        unrestricted_params,
        returns,
    )
