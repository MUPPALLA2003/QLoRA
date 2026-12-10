import torch
import torch.nn as nn
from .base_layer import LoRABaseLayer
import bitsandbytes as bnb
import bitsandbytes.nn as bnn
import math

class QLoRALinearLayer(bnn.Linear4bit,LoRABaseLayer):

    def __init__(self,in_features:int,out_features:int,bias:bool,rank:int,lora_alpha:int,lora_p:float,use_rslora:bool,**kwargs) -> None:

        bnn.Linear4bit.__init__(self,in_features,out_features,bias=bias,**kwargs)
        LoRABaseLayer.__init__(self,rank=rank,lora_alpha=lora_alpha,lora_p=lora_p,use_rslora=use_rslora)
        
        assert rank > 0, "LoRA is not defined for negative and zero rank"

        self.weight.requires_grad = False

        if self.bias is not None:

            self.bias.requires_grad = False

        self.lora_A = nn.Parameter(torch.zeros(in_features,rank))
        self.lora_B = nn.Parameter(torch.zeros(rank,out_features))

        self._initialize_weights(self.lora_A.T,self.lora_B)

    def _initialize_weights(self,layer_A:nn.Parameter,layer_B:nn.Parameter) -> None:

        nn.init.kaiming_uniform_(layer_A,a = math.sqrt(5))
        nn.init.zeros_(layer_B)
        
    def _merge_weights(self):

        if self.quant_state is not None:

            weight = bnb.functional.dequantize_4bit(self.weight.data.clone(),self.quant_state)

        else:

            weight = self.weight.data.clone()

        merged_weight = weight.data + (self.lora_A @ self.lora_B).T * self.scaling

        state_dict = {"weight": merged_weight}

        if self.bias is not None:

            state_dict["bias"] = self.bias.data

        merged_linear = nn.Linear(self.in_features,self.out_features,bias=True if self.bias is not None else False,device=merged_weight.device,dtype=merged_weight.dtype)
        
        merged_linear.load_state_dict(state_dict)

        return merged_linear

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        
        orig_layer_out = bnn.Linear4bit.forward(self,x)
        lora_mult = (self.lora_A @ self.lora_B) * self.scaling
        low_rank_out = self.lora_drop(x) @ lora_mult
        output = orig_layer_out + low_rank_out
        
        return output

        
