import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_layer import LoRABaseLayer

class QLoRAEmbedding(nn.Embedding,LoRABaseLayer):

    def __init__(self,num_embeddings:int,embedding_dim:int,rank:int,lora_alpha:int,lora_p: float,use_rslora: bool,**kwargs) -> None:

        nn.Embedding.__init__(self,num_embeddings,embedding_dim,**kwargs)
        LoRABaseLayer.__init__(self,rank,lora_alpha,lora_p,use_rslora)

        assert rank > 0, "Rank must be greater than zero"

        self.weight.requires_grad = False
        self.lora_A = nn.Parameter(torch.zeros(num_embeddings,rank,device=self.weight.device,dtype=self.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(rank,embedding_dim,device=self.weight.device,dtype=self.weight.dtype))

        self._initialize_weights(self.lora_A,self.lora_B)

    def _initialize_weights(self,layer_A: nn.Parameter,layer_B:nn.Parameter) -> None:

        nn.init.normal_(layer_B)
        nn.init.zeros_(layer_A)

    def _merge_weights(self) -> nn.Embedding:

        merged_weights = self.weight.data + (self.lora_A @ self.lora_B) * self.scaling
        state_dict = {"weight" : merged_weights}

        merged_emb = nn.Embedding(
            self.num_embeddings,
            self.embedding_dim,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse,
            device=self.weight.device,
            dtype=self.weight.dtype
        )

        merged_emb.load_state_dict(state_dict)

        return merged_emb

    def forward(self,x:torch.Tensor) -> torch.Tensor:

        original_out = F.embedding(
            input=x,
            weight=self.weight,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse
        )

        low_rank_A_output = F.embedding(
            input=x,
            weight=self.lora_A,
            padding_idx=self.padding_idx,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            scale_grad_by_freq=self.scale_grad_by_freq,
            sparse=self.sparse
        )

        low_rank_output = (low_rank_A_output @ self.lora_B) * self.scaling

        return original_out + low_rank_output