# Models (`src/models/`)

Pasta local destinada ao cache do modelo base Qwen e aos pesos finetunados usados opcionalmente no pipeline.

## Estrutura

- `cache/`: cache do Hugging Face Hub com o modelo base completo `Qwen/Qwen-Image-2.1` (usado por padrão quando nenhuma flag de peso finetunado é informada).
- `weights/`: pesos finetunados do projeto (ex.: adaptadores LoRA `.safetensors`), carregados **somente** quando a flag `--weights` é passada na execução do pipeline.

Os arquivos dentro de `weights/` e `cache/` são ignorados pelo Git via `.gitignore`.

## Download do modelo base para o cache

```bash
# Simular (ver lista de arquivos e tamanho total sem baixar)
uv run scripts/download_qwen_image_2_1.py --dry-run

# Baixar o modelo completo Qwen/Qwen-Image-2.1 (~30.86 GB) para src/models/cache/
uv run scripts/download_qwen_image_2_1.py
```

## Uso no pipeline

```bash
# Usa por padrão o Qwen/Qwen-Image-2.1 normal (a partir de src/models/cache/) em GPU
uv run src/main.py --images caminho/da/pasta_com_fotos --output-dir results/saida

# Carrega um peso finetunado específico de src/models/weights/
uv run src/main.py --images caminho/da/pasta_com_fotos --weights meu_lora.safetensors --output-dir results/saida

# Teste rápido local sem GPU
uv run src/main.py --mock --no-display
```
