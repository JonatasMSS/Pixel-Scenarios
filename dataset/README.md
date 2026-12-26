# Dataset — Pixel Scenario

Estrutura base para organização dos arquivos do dataset do projeto.

## Estrutura de pastas

- `raw/` — Cenas `.blend`, modelos 3D, texturas e arquivos brutos de entrada.
- `renders/` — Imagens renderizadas diretamente pelo Blender (ex.: múltiplos ângulos, iluminação, passes).
- `processed/` — Imagens finais tratadas (ex.: pixelização, redimensionamento, recortes, normalização).
- `metadata/` — Metadados, anotações, manifestos e configurações de câmera/cena (`.json`, `.csv`).

## Boas práticas

- Evite versionar arquivos binários muito pesados diretamente no Git (use Git LFS ou descomente as regras de `dataset/` no `.gitignore` na raiz do projeto).
- Mantenha nomes consistentes entre `renders/`, `processed/` e `metadata/` para facilitar scripts de automação.
