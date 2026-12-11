import numpy as np

#def gradient_direction_magnitude(gradient: list) -> dict:
#    """
#    Calculate the magnitude and direction of a gradient vector.
#    
#    Args:
#        gradient: A list representing the gradient vector
#    
#    Returns:
#        Dictionary containing:
#        - magnitude: The L2 norm of the gradient
#        - direction: Unit vector in direction of steepest ascent
#        - descent_direction: Unit vector in direction of steepest descent
#    """
#    result = {}
#
#    gradient = np.array(gradient)
#    magnitude = np.linalg.norm(gradient, ord=2)
#    result['magnitude'] = magnitude
#
#    if magnitude == 0.0:
#        result['direction'] = [magnitude, magnitude]
#        result['descent_direction'] = None
#    else:
#        direction = gradient / magnitude
#        result['direction'] = direction
#        result['descent_direction'] = -direction
#
#    return result
#
#    import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    gradient = np.array(gradient, dtype=float)

    magnitude = np.linalg.norm(gradient, ord=2)

    if magnitude == 0:
        direction = np.zeros_like(gradient)
    else:
        direction = gradient / magnitude

    descent_direction = -direction

    return {
        'magnitude': float(magnitude),
        'direction': direction.tolist(),
        'descent_direction': descent_direction.tolist()
    }