import torch
import torch.nn as nn
from typing import List


class Solution:

    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        # Forward pass through the model.
        # After each ReLU layer, compute the fraction of neurons that are dead.
        # A neuron is dead if it outputs 0 for ALL samples in the batch.
        # Return a list of dead fractions (one per ReLU layer), rounded to 4 decimals.
        l=[]
        for layer in model:
            x= layer(x)
            if(isinstance(layer,nn.ReLU)):
                ded=((x==0).all(dim=0)).float().mean().item()
                l.append(round(ded,4))
        return l
        pass

    def suggest_fix(self, dead_fractions: List[float]) -> str:
        # Given dead fractions per ReLU layer, suggest a fix.
        # Check in this order:
        # 1. 'use_leaky_relu' if any layer has dead fraction > 0.5
        # 2. 'reinitialize' if the first layer has dead fraction > 0.3
        # 3. 'reduce_learning_rate' if dead fraction strictly increases
        #    with depth AND the last layer's fraction > 0.1
        # 4. 'healthy' if max dead fraction < 0.1
        # 5. 'healthy' otherwise
        l=dead_fractions
        if(any(i>0.5 for i in l)):
            return 'use_leaky_relu'
        if(l[0]>0.3):
            return 'reinitialize'
        
        if (all(l[i] < l[i+1] for i in range(len(l)-1)) and l[-1]>0.1 ):
            return 'reduce_learning_rate'
        if(max(l)<0.1):
            return 'healthy'
        return 'healthy'
        pass
