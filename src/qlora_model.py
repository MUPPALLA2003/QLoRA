import torch
import torch.nn as nn
from typing import List,Literal
from .qlora_linear import QLoRALinearLayer
from .qlora_conv2d import QLoRAConv2d
from .qlora_embedding import QLoRAEmbedding
from safetensors.torch import save_file

class QLoRAModel(nn.Module):

    def __init__(self,model:nn.Module,rank:int,lora_alpha:int,lora_p:float,use_rslora:bool,target_modules:List[str] | str,exclude_modules:List[str] | str,bias:Literal["none","all","lora_only"],quant_type:str="nf4",double_quant:bool=True,compute_dtype:torch.dtype=None) -> None:

        super().__init__()

        self.model = model
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.lora_p = lora_p
        self.use_rslora = use_rslora
        self.target_modules = target_modules
        self.exclude_modules = exclude_modules
        self.bias = bias
        self.quant_kwargs = dict(quant_type=quant_type,compress_statistics=double_quant,compute_dtype=compute_dtype)

        if self.target_modules is None:

            self.target_modules = []

        elif isinstance(self.target_modules,str):

            self.target_modules = [target_modules]

        if self.exclude_modules is None:

            self.exclude_modules = []

        elif isinstance(self.exclude_modules,str):

            self.exclude_modules= [exclude_modules]

        self.original_params = self._num_trainable_params()
        self._disable_all_grads()
        self._apply_lora(self.model)
        self._bias_setting()
        self.lora_params = self._num_trainable_params()

    def _num_trainable_params(self) -> int:

        total_trainable_params = 0

        for param in self.model.parameters():

            if param.requires_grad:

                total_trainable_params += param.numel()

        return total_trainable_params

    def _exclude_module_name_check(self,name) -> bool:

        return any([ex in name for ex in self.exclude_modules]) 

    def _target_module_name_check(self,name) -> bool:
    
        return any([tgt in name for tgt in self.target_modules]) 

    def _disable_all_grads(self) -> None:

        for name,param in self.model.named_parameters():

            if not self._exclude_module_name_check(name):

                param.requires_grad = False

    def _bias_setting(self) -> None:

        for name,param in self.model.named_parameters():

            if not self._exclude_module_name_check(name):

                if ".bias" in name:

                    if self.bias == "none":

                        param.requires_grad = False

                    elif self.bias == "all":

                        param.requires_grad = True

                    elif (self.bias == "lora_only") and self._target_module_name_check(name):

                        param.requires_grad = True

    def _apply_lora(self,module:nn.Module) -> None:

        for name,child in module.named_children():

            if self._target_module_name_check(name) and not self._exclude_module_name_check(name):

                if isinstance(child,nn.Linear):

                    new_layer = QLoRALinearLayer(in_features=child.in_features,
                                                out_features=child.out_features,
                                                bias = True if child.bias is not None else False,
                                                rank = self.rank,
                                                lora_alpha=self.lora_alpha,
                                                lora_p=self.lora_p,
                                                use_rslora=self.use_rslora,
                                                **self.quant_kwargs)

                    new_layer._load_pretrained_weights(child.state_dict())
                    setattr(module,name,new_layer)

                elif isinstance(child,nn.Conv2d):

                    new_layer = QLoRAConv2d(in_channels=child.in_channels, 
                                           out_channels=child.out_channels, 
                                           kernel_size=child.kernel_size, 
                                           stride=child.stride, 
                                           padding=child.padding, 
                                           bias=True if child.bias is not None else False,
                                           rank=self.rank, 
                                           lora_alpha=self.lora_alpha, 
                                           lora_p=self.lora_p, 
                                           use_rslora=self.use_rslora,
                                           **self.quant_kwargs)
                    
                    new_layer._load_pretrained_weights(child.state_dict())
                    setattr(module,name,new_layer)

                elif isinstance(child,nn.Embedding):

                    new_layer = QLoRAEmbedding(num_embeddings=child.num_embeddings, 
                                              embedding_dim=child.embedding_dim, 
                                              rank=self.rank, 
                                              lora_alpha=self.lora_alpha, 
                                              lora_p=self.lora_p, 
                                              use_rslora=self.use_rslora,
                                              padding_idx=child.padding_idx,
                                              max_norm=child.max_norm,
                                              norm_type=child.norm_type,
                                              scale_grad_by_freq=child.scale_grad_by_freq,
                                              sparse=child.sparse)
                    
                    new_layer._load_pretrained_weights(child.state_dict())
                    setattr(module,name,new_layer)

            if (len(list(child.children())) > 0) and not self._exclude_module_name_check(name):

                self._apply_lora(child)

    def _merge_weights(self,module):

        for name,child in module.named_children():

            if isinstance(child,(QLoRALinearLayer,QLoRAEmbedding,QLoRAConv2d)):

                merged_layer = child._merge_weights()
                setattr(module,name,merged_layer)

            else:

                if len(list(child.children())) > 0:

                    self._merge_weights(child)

    def _save_model(self,path:str,merge_weights:bool):

        def _detach_cpu(param):

            return param.detach().cpu()

        if merge_weights:

            self._merge_weights(self.model)
            state_dict = {name:_detach_cpu(param) for (name,param) in self.named_parameters()}

        else:

            state_dict = {name:_detach_cpu(param) for (name,param) in self.named_parameters() if (param.requires_grad)}

        save_file(state_dict,path)                         

    def forward(self,*inputs,**kwargs):

        return self.model(*inputs,**kwargs)