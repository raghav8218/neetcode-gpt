import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        # w: 1D weight array (same length as x)
        # b: scalar bias
        # activation: "sigmoid" or "relu"
        #
        # Pre-activation: z = dot(x, w) + b
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        # ReLU: max(0, z)
        # return round(your_answer, 5)
        ans=np.sum(x*w)
        ans+=b
        if(activation=='sigmoid'):
            ans= round(1/(1+math.exp(-ans)),5)
        else:
            ans= round(max(0,ans),5)
        if(ans==0):
            return 0.0
        return ans
        pass
