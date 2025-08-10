# create a function to test if number is even or odd
def is_even_or_odd(number):
    """Check if a number is even or odd."""
    if number % 2 == 0:
        return "Even"
    else:
        return "Odd"
    
#function to test if number is prime
def is_prime(number):
    """Check if a number is prime."""
    if number <= 1:
        return False
    for i in range(2, int(number**0.5) + 1):
        if number % i == 0:
            return False
    return True

def forecast_price(current_price):
    """this function forecasts the price based on ARIMA model.""" 
    from statsmodels.tsa.arima.model import ARIMA
    import numpy as np

    # Generate some dummy data for the sake of example
    data = np.random.normal(loc=current_price, scale=5, size=100)
    
    # Fit ARIMA model
    model = ARIMA(data, order=(1, 1, 1))
    model_fit = model.fit()
    
    # Forecast the next value
    forecast = model_fit.forecast(steps=1)
    
    return forecast[0]

#function to test if number is prime
# this should handle edge cases like 0,1,negative numbers
def is_prime_safe(number):
    """Check if a number is prime, handling edge cases."""
    if not isinstance(number, int) or number < 0:
        return "Input must be a non-negative integer."
    return is_prime(number)