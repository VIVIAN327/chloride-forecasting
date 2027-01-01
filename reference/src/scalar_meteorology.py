"""Exact algebraic reduction of the author's prompt_num=1 meteorology branch.

LayerNorm over one scalar returns its bias and has zero input/scale derivative.
The final post-norm TransformerEncoder therefore returns norm2.bias at every
token. All original parameters/state keys remain present and unchanged. This
avoids materializing attention matrices that the final scalar norm discards.
No change is applied to pretraining or to the original CNN-GRU.
"""
from __future__ import annotations
import types
import torch

def install_scalar_exact_path(model):
    attention=model.core.combined_attention.meteorology_attention
    layers=attention.transformer_encoder.layers
    if len(layers)!=1 or attention.memory.memory_dim!=1:
        raise ValueError('Reduction is valid only for the verified single-layer scalar branch')
    layer=layers[-1]
    if layer.norm_first or tuple(layer.norm2.normalized_shape)!=(1,) or layer.norm2.bias is None:
        raise ValueError('Reduction requires post-LayerNorm over one scalar with bias')
    if not hasattr(attention,'_original_full_forward'):
        attention._original_full_forward=attention.forward
    def equivalent_forward(self,water_data,weather_data):
        if water_data.shape[-1]!=1 or weather_data.shape[-1]!=1:
            raise ValueError('Scalar branch dimension changed')
        beta=self.transformer_encoder.layers[-1].norm2.bias
        constant=beta.reshape(1,1,1,1,1).expand(water_data.shape[0],water_data.shape[1],
                  water_data.shape[2]+weather_data.shape[2],1,1)
        return self.memory(constant)
    attention.forward=types.MethodType(equivalent_forward,attention)
    return model
