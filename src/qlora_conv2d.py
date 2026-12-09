import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_layer import LoRABaseLayer
import bitsandbytes as bnb
import bitsandbytes.nn as bnn
import math

class QLoRAConv2d(bnn.Linear4bit,LoRABaseLayer):

    def __init__(self,in_channels,out_channels,kernel_size,stride,padding,bias,rank,lora_alpha,lora_dropout,use_rslora,**kwargs):
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size,kernel_size) if isinstance(kernel_size,int) else kernel_size
        self.stride = (stride,stride) if isinstance(stride,int) else stride
        self.padding = (padding,padding) if isinstance(padding,int) else padding    

        bnn.Linear4bit.__init__(self,input_features=(self.kernel_size[0] * self.kernel_size[1] * self.in_channels),output_features=self.out_channels,bias=bias,**kwargs)
        LoRABaseLayer.__init__(self,rank=rank,lora_alpha=lora_alpha,lora_dropout=lora_dropout,use_rslora=use_rslora)
        
        assert rank > 0, "Rank must always be positive"

        self.weight.requires_grad = False

        if self.bias is not None:

            self.bias.requires_grad = False
    
        self.lora_A = nn.Parameter(torch.zeros(rank,self.in_channels,*self.kernel_size))
        self.lora_B = nn.Parameter(torch.zeros(rank,self.out_channels))
        self._initialize_weights(self.lora_A,self.lora_B)

    def _initialize_weights(self,layer_A:nn.Parameter,layer_B:nn.Parameter):

        nn.init.kaiming_uniform_(layer_A,a=math.sqrt(5))
        nn.init.zeros_(layer_B)    

    def _merge_weights(self):

        if self.quant_state is not None:

            weight = bnb.functional.dequantize_4bit(self.weight.data.clone(),self.quant_state)

        else:

            weight = self.weight.data.clone()
        
        weight = weight.reshape(self.out_channels,self.in_channels,*self.kernel_size)    
        lora_A_flatten = self.lora_A.flatten(1)
        lora_mult = (self.lora_B.T @ lora_A_flatten) * self.scaling
        lora_mult = lora_mult.reshape(self.out_channels,self.in_channels,*self.kernel_size)
        merged_weight = weight + lora_mult
        state_dict = {"weight": merged_weight}

        if self.bias is not None:

            state_dict["bias"] = self.bias

        merged_conv = nn.Conv2d(self.in_channels,                   
                                self.out_channels,                                
                                kernel_size=self.kernel_size,
                                stride=self.stride,
                                padding=self.padding,
                                bias=True if self.bias is not None else False)
        
        merged_conv.load_state_dict(state_dict)

        return merged_conv

    def forward(self,x):
     
        unfolded_x = F.unfold(input=x,
                              kernel_size=self.kernel_size,
                              stride=self.stride,
                              padding=self.padding)

        unfolded_x = unfolded_x.transpose(1,2)
        proj_unfolded_x = bnn.Linear4bit.forward(self,unfolded_x)
        proj_unfolded_x = proj_unfolded_x.transpose(1,2)
        H_out = (x.shape[2] + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        W_out = (x.shape[3] + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        quant_out = proj_unfolded_x.reshape(-1, self.out_channels, H_out, W_out)

        lora_rank_A_output = F.conv2d(input=x,
                                      weight=self.lora_A,
                                      bias=None,
                                      stride=self.stride,
                                      padding=self.padding)

        lora_rank_A_output = lora_rank_A_output.permute(0,2,3,1)
        low_rank_output = (self.lora_dropout(lora_rank_A_output) @ self.lora_B) * self.scaling
        low_rank_output = low_rank_output.permute(0,3,1,2)
        output = quant_out + low_rank_output

        return output