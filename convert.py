import os
from litert_torch.generative.examples.gemma3 import gemma3
from litert_torch.generative.utilities import converter
from litert_torch.generative.utilities.export_config import ExportConfig
from litert_torch.generative.layers import kv_cache

# Metadata for FunctionGemma
llm_metadata = r"""start_token: {
    token_ids: {
        ids: [ 2 ]
    }
}

stop_tokens: {
    token_str: "<start_function_response>"
}
stop_tokens: {
    token_str: "<end_of_turn>"
}

llm_model_type: {
    function_gemma: {}
}
"""

checkpoint_dir = "./finetuned-model" 
litertlm_output_dir = './dist'

os.makedirs(litertlm_output_dir, exist_ok=True)

# Create the LLM metadata file
metadata_path = os.path.join(litertlm_output_dir, 'base_llm_metadata.textproto')
with open(metadata_path, 'w') as f:
  f.write(llm_metadata)

# Import the weights and build the PyTorch model
print("Loading fine-tuned PyTorch model...")
pytorch_model = gemma3.build_model_270m(checkpoint_dir)

# Setup the export configurations
export_config = ExportConfig()
export_config.kvcache_layout = kv_cache.KV_LAYOUT_TRANSPOSED
export_config.mask_as_input = True

# Prompt user for a model prefix
prefix = input("Enter modelname prefix (default: finetuned): ").strip()
if not prefix:
    prefix = "finetuned"
output_prefix = f"{prefix}-functiongemma"

# Convert to LiteRT-LM Format
print("Starting conversion to .litertlm format. This may take a few minutes...")
converter.convert_to_litert(
    pytorch_model,
    output_path=litertlm_output_dir,
    output_name_prefix=output_prefix,
    prefill_seq_len=256,
    kv_cache_max_len=1024,
    quantize="dynamic_int8",
    export_config=export_config,
    tokenizer_model_path=os.path.join(checkpoint_dir, 'tokenizer.model'),
    base_llm_metadata_path=metadata_path,
    output_format="litertlm",
)

print(f"Success! Model saved to: {litertlm_output_dir}/{output_prefix}_q8_ekv1024.litertlm")
