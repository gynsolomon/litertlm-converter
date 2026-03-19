# LiteRT-LM Model Converter

This utility converts fine-tuned Gemma 3 (270M) PyTorch models into the **LiteRT-LM** (`.litertlm`) format, optimized for on-device inference with 8-bit dynamic quantization.

## Project Structure

- `convert.py`: The main conversion script.
- `finetuned-model/`: Place your PyTorch model checkpoint and `tokenizer.model` here (ignored by git).
- `dist/`: The directory where the converted `.litertlm` model and metadata will be saved (ignored by git).
- `requirements.txt`: Python dependencies for the conversion environment.

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your model:**
   Place your fine-tuned model files into the `finetuned-model/` directory. Ensure `tokenizer.model` is present in this folder.

## Usage

Run the conversion script:
```bash
python convert.py
```

The script will prompt you for a **modelname prefix**. 
- If you provide a prefix (e.g., `my-model`), the output will be named `my-model-functiongemma_q8_ekv1024.litertlm`.
- If you leave it empty, it defaults to `finetuned-functiongemma_q8_ekv1024.litertlm`.

The final converted model will be available in the `dist/` directory.

## Conversion Details
- **Quantization**: `dynamic_int8`
- **KV Cache Layout**: Transposed
- **Max KV Cache Length**: 1024
- **Prefill Sequence Length**: 256
- **Format**: `.litertlm`
