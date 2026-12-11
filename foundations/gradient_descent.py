class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        #5-0.02 =4
        #4-0.02 =3.2
        #x-0.02x = 0.98x
        #0.98*5
        #5*(0.98)^10=
        # Round final answer to 5 decimal places
        ans = round(init * ((1 - 2 * learning_rate) ** iterations), 5)
        if ans==0:
            return 0.0
        if ans.is_integer():
            return int(ans)

        return ans
        pass
