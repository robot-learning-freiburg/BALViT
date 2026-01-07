import loralib as lora

from .vit import VisionTransformer

import torch.nn as nn

class LoRAViT(VisionTransformer):
    def __init__(
            self, 
            lora_r=8,
            lora_qkv=[True, False, True],
            lora_fc=False,
            lora_r_fc=8,
            *args,
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        print(f"Applying LoRA with r={lora_r}, qkv={lora_qkv}, and fc={lora_fc}")
        self._apply_lora(lora_r, lora_qkv, lora_fc, lora_r_fc)

    def _apply_lora(self, lora_r, lora_qkv, lora_fc, lora_r_fc):
        # Iterate over all sub-modules of the ViT model
        for name, module in self.named_modules():
            print("Name of module: ", name)
            # === Replace QKV layers ===
            if "attn.qkv" in name and True in lora_qkv:
                in_feat = module.in_features
                out_feat = module.out_features
                lora_qkv_layer = lora.MergedLinear(in_feat, out_feat, r=lora_r, enable_lora=lora_qkv)

                parent_module = self
                name_parts = name.split('.')
                for part in name_parts[:-1]:
                    parent_module = getattr(parent_module, part)
                setattr(parent_module, name_parts[-1], lora_qkv_layer)
                print(f"Replaced {name} with a LoRA-adapted QKV layer.")

            # === Replace fully connected layers in the MLP blocks if enabled ===
            # We assume that the fc layers are part of the MLP block and that their names contain both "mlp" and "fc".
            elif lora_fc and "mlp" in name and "fc" in name and isinstance(module, nn.Linear):
                in_feat = module.in_features
                out_feat = module.out_features
                # Here, we simply enable LoRA on these layers.
                lora_fc_layer = lora.Linear(in_feat, out_feat, r=lora_r_fc)
                
                # Find the parent module to perform the replacement.
                parent_module = self
                name_parts = name.split('.')
                for part in name_parts[:-1]:
                    parent_module = getattr(parent_module, part)
                setattr(parent_module, name_parts[-1], lora_fc_layer)
                print(f"Replaced {name} with a LoRA-adapted FC layer.")
