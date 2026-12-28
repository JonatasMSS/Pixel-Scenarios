# Dataset — Pixel Scenario

- `raw/` guarda as nuvens PLY de entrada. Coleções externas ficam em subpastas com a origem e as condições de acesso.
- `results/` na raiz do projeto recebe os PNGs do PyVista.
- `renders/` guarda os renders anteriores.
- `processed/` guarda as imagens tratadas.
- `metadata/` guarda metadados e registros dos testes.

## Coleções residenciais

- [ScanNet](raw/scannet/README.md) tem acesso condicionado ao envio do termo de uso.
- [ARKitScenes](raw/arkitscenes/README.md) contém uma sala de estar e um PLY de pontos XYZ/RGB pronto para renderizar.
- [Redwood Living Room](raw/redwood/README.md) contém um fragmento colorido de uma sala de estar.

## Ambiente

Na raiz do repositório, crie a `.venv` se ela ainda não existir:

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python pyvista 'vtk>=9.5' pillow tqdm
```

O modo de malha também requer Open3D. Ele é executado em um subprocesso do mesmo script e pode usar um interpretador separado via `--open3d-python`.

```sh
uv pip install --python .venv/bin/python 'open3d-cpu==0.20.0'
```

## Renderização

```sh
.venv/bin/python dataset/render_isometric_pyvista.py \
  --input dataset/raw/rosedown_house.ply \
  --output-dir results/Resultado_1
```

O modo padrão, `points`, renderiza a nuvem com as cores originais. O script salva quatro PNGs transparentes diretamente na pasta de saída, no formato `<nome>_Angulo <graus>.png`.
A barra de progresso mostra a leitura, a preparação da cena, o enquadramento e o salvamento de cada ângulo.

| Opção | Descrição |
|---|---|
| `--mode pixel-art` | Render ortográfico em baixa resolução e paleta quantizada. Use `--pixel-resolution` e `--palette-size` para ajustar. |
| `--mode voxel` | Cubos 3D coloridos pela média dos pontos em cada célula. Ajuste a aresta com `--voxel-size`. |
| `--mode mesh` | Reconstrução com Ball Pivoting, Poisson ou Alpha Shapes via `--mesh-method`. Em nuvens densas, `--mesh-voxel-size` reduz os pontos antes de reconstruir. |

Use `--help` para consultar os demais parâmetros. Escolha uma pasta de saída distinta para cada modo quando quiser preservar os PNGs de todos eles.

### Renderização em lote

```sh
.venv/bin/python dataset/render_isometric_pyvista.py \
  --input-dir dataset/raw/tu-cse \
  --mode points --cutaway --angles 0 90 180 \
  --output-dir results/tu-cse_cutaway
```

`--input-dir` inclui os arquivos PLY nas subpastas e reproduz essa estrutura relativa sob `--output-dir`. Por exemplo, os PNGs de `D5_apartamento/D5-PCs.ply` ficam em `results/tu-cse_cutaway/D5_apartamento/`. O lote processa uma cena por vez e sinaliza as falhas ao final.

### Vista de interior com recorte

```sh
.venv/bin/python dataset/render_isometric_pyvista.py \
  --input dataset/raw/tu-cse/D5_apartamento/D5-PCs.ply \
  --cutaway --angles 0 90 180 \
  --output-dir results/teste_cutaway/tu-cse
```

`--cutaway` funciona em `points` e `pixel-art`. Ele estima o nível do teto e os planos das paredes externas, então abre as paredes voltadas à câmera em cada vista. O recorte pressupõe eixo Z vertical e paredes externas predominantemente ortogonais entre si. As divisórias internas podem permanecer no render.
