import torch
import torch.nn as nn
import math
from typing import List


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        torch.manual_seed(0)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        std=(math.sqrt(2/(fan_in+fan_out)))
        return torch.round((torch.randn(fan_out,fan_in)*std),decimals=4).tolist()
        pass

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        torch.manual_seed(0)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        std=(math.sqrt(2/(fan_in)))
        return torch.round((torch.randn(fan_out,fan_in)*std),decimals=4).tolist()
        pass

    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        torch.manual_seed(0)
        # Use torch.manual_seed(0) once at the start.
        wts=[]
        for i in range(num_layers):
            if(i==0):
                inp=input_dim
            else:
                inp=hidden_dim
            out=hidden_dim
            if(init_type=='xavier'):
                std=math.sqrt(2/(inp+out))
            elif(init_type=='kaiming'):
                std=math.sqrt(2/inp)
            else:
                std=1
            wt=torch.randn(out,inp)*std
            wts.append(wt)
        x= torch.randn(1,input_dim)
        res=[]
        for w in wts:
            x=torch.relu(x@w.T)
            res.append(round(x.std().item(), 2))
        return res
        # Sample all weights in layer order with torch.randn(out_dim, in_dim) * std:
        # first (hidden_dim, input_dim), then (hidden_dim, hidden_dim).
        # Keep weights unrounded; do not call the init helpers, which reset the seed.
        # Then sample x = torch.randn(1, input_dim) without resetting the seed.
        # Apply x = torch.relu(x @ W.T) at every layer, with no biases.
        # Return the std of activations after each layer, rounded to 2 decimals.
        # Use round(x.std().item(), 2) with PyTorch's default sample std.
        pass
