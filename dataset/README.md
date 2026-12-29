# Dataset — Pixel Scenario

- `raw/` guarda as nuvens PLY de entrada. Coleções externas ficam em subpastas com a origem e as condições de acesso.
- `results/` na raiz do projeto recebe os PNGs do PyVista.
- `renders/` guarda os renders anteriores.
- `processed/` guarda as imagens tratadas.
- `metadata/` guarda metadados e registros dos testes.

## Coleções residenciais

- [ScanNet](raw/scannet/README.md) tem acesso condicionado ao envio do termo de uso.
- [ARKitScenes](raw/arkitscenes/README.md) contém uma sala de estar e um PLY de pontos XYZ/RGB pronto para renderizar.
- [Redwood](raw/redwood/README.md) reúne uma amostra de sala de estar e as nuvens mescladas de apartamento, quarto, sala de reuniões e lobby. Guarde cada cena em `raw/redwood/<cena>/`. [Downloads oficiais](https://www.redwood-data.org/indoor_lidar_rgbd/download.html)
- **TU-CSE** fornece um PLY por ambiente. Guarde os PLYs `D1-PCs.ply` a `D5-PCs.ply` em pastas individuais dentro de `raw/tu-cse/`. O lote local contém D1, D2, D3 e D5. [Arquivos e licença](https://depositonce.tu-berlin.de/items/e8e9d644-96bf-41bf-a30f-cf38494d1ab5)
- **LiDAR-Net Living** fica em `raw/lidar-net/living/area_XX/`, agrupado pelo prefixo `cloud_XX_` de cada PLY. O ZIP importado contém 28 cômodos e 5 corredores, distribuídos em quatro áreas. [Downloads oficiais](https://lidar-net.njumeta.com/index.php/download/)

O Git inclui as quatro amostras pequenas na raiz de `raw/`. Baixe as coleções externas das fontes acima para renderizá-las em lote. Os renders gerados ficam em `results/`.

O [adaptador LoRA do Isometric NYC](models/isometric-nyc/README.md) fica em `models/`, com o checkpoint baixado separadamente.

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

`--cutaway` funciona em `points` e `pixel-art` (em NumPy puro, sem depender de Open3D). Ele aplica a metodologia de **Anagnostopoulos et al. (2016)** (*"Detection of walls, floors and ceilings in point cloud data"*) sobre nuvens Z-up:

1. **Pré-processamento e alinhamento XY**: voxelização adaptativa determinística e alinhamento ao eixo horizontal dominante.
2. **Extração de estratos horizontais**: projeções nos planos X-Z e Y-Z para isolar os níveis de piso e tetos (inclusive tetos rebaixados ou em múltiplos níveis).
3. **Segmentação planar iterativa (RANSAC)**: extração dos planos dominantes em NumPy puro com refinamento SVD, ordenados por contagem decrescente de pontos.
4. **Classificação contextual**: distingue `floor`, `ceiling` e `wall` de mobiliário (camas, mesas, cômodas e portas abertas) por orientação da normal (`±15°`), altura relativa, cobertura vertical, ocupação planar 2D e posição perimetral.
5. **Recorte dependente da vista**: remove os planos de teto (e o corte superior), abre as paredes estruturais voltadas à câmera preservando o piso e elimina fragmentos desconexos flutuantes (como lustres e sobras de vigas/persianas).

Use `--cutaway-wall-margin`, `--cutaway-ceiling-cut` e `--cutaway-keep-floating` para ajustar o recorte. O método pressupõe eixo Z vertical, suporta ambientes rotacionados no plano XY e paredes não ortogonais; divisórias internas podem permanecer no render.

## Renderização via Blender (`render_isometric_blender.py`)

O script `dataset/render_isometric_blender.py` carrega nuvens PLY diretamente no **Blender 5.x** (sem exigir PyVista, Pillow ou Open3D no Python interno do Blender) e opera em modo **dual-entry**:

- **Modo interativo (GUI, padrão)**: abre o Blender com a cena montada (ou pronto para escolher o `.ply` diretamente no painel se executado sem `--input`), câmera enquadrada e o painel lateral **View3D > UI > Pixel Scenario** (com seletor direto de arquivo `.ply`, posição/rotação/escala do alvo, seletor de modo, controle de `--pixel-size`/`--palette-size`, sliders de câmera e remoção automática de paredes sensível à posição da câmera em tempo real). Edições manuais feitas no Blender — como **deletar pontos no Edit Mode** ou **mover/rotacionar/escalar o objeto (`G`/`R`/`S`)** — são preservadas automaticamente ao trocar modo, ângulo, pixelização ou recorte, e só voltam ao estado original ao clicar em **Resetar Tudo** (ou carregar outro `.ply`).
- **Modo headless (`--background` / `-b` / `--headless`)**: executa em segundo plano, gera os PNGs transparentes `<nome>_Angulo <graus>.png` e encerra automaticamente.

```sh
# Abre no Blender pronto para escolher o PLY diretamente pelo painel lateral (N)
python3 dataset/render_isometric_blender.py

# Abre no Blender com um PLY inicial, modo híbrido e recorte automático de paredes
python3 dataset/render_isometric_blender.py \
  --input dataset/raw/dotproduct_bedroom_cutaway.ply \
  --mode hybrid --auto-remove-walls

# Renderização headless (batch ou cena única)
python3 dataset/render_isometric_blender.py --background \
  --input dataset/raw/dotproduct_bedroom_cutaway.ply \
  --mode hybrid --auto-remove-walls \
  --angles 0 90 180 270 \
  --output-dir results/blender_hybrid

# Execução direta pelo binário do Blender
blender --background --factory-startup \
  --python dataset/render_isometric_blender.py -- \
  --input dataset/raw/rosedown_house.ply \
  --mode pixel --pixel-size 8 --palette-size 32 \
  --output-dir results/blender_pixel
```

O binário do Blender é resolvido via `--blender-bin`, variável `PIXEL_SCENARIO_BLENDER`, `PATH` ou `~/.local/bin/blender`.

### Modos disponíveis (`--mode`)

| Modo | Aliases | Descrição |
|---|---|---|
| `default` | `padrao`, `padrão`, `points` | Nuvem de pontos direta via Geometry Nodes (`Mesh to Points`, ou quads orientados à câmera no Workbench) com cores RGB fiéis do PLY (`--point-size`). |
| `mesh` | — | Malha sólida colorida. Usa por padrão reconstrução nativa no Blender (`--mesh-method blender_volume`: *Points to Volume → Volume to Mesh* com transferência de cor por ponto mais próximo), com suporte opcional a `ball_pivoting`, `poisson` e `alpha_shape` via Open3D (`--open3d-python`). |
| `pixel` | `pixel-art` | Render ortográfico isométrico sem anti-aliasing, pixelizado por `--pixel-size` (padrão `8`), quantizado em NumPy puro (Median Cut) para `--palette-size` cores com fundo transparente e reamostrado com *nearest-neighbor*. |
| `voxel` | — | Voxelização 3D em NumPy puro com média RGB por célula (`--voxel-size`) e cubos iluminados no Blender com cores por vértice/instância. |
| `hybrid` | `hibrido` | Combina uma base estrutural sólida (reduzindo frestas e buracos de fundo via `--hybrid-base voxel\|mesh`, com oclusão ambiental e sombras suaves do Blender) com sobreposição de pontos de alta definição da nuvem original (`--hybrid-point-blend`), aceitando pixelização opcional quando `--pixel-size > 1` e/ou quantização de paleta via `--palette-size`. |

### Principais parâmetros

- **Remoção automática de paredes (`--auto-remove-walls` / `--cutaway`)**: reutiliza o detector estrutural de Anagnostopoulos et al. (2016) em todos os 5 modos, recalculando teto e paredes voltadas à câmera a cada ângulo (e em tempo real na GUI ao mover a câmera). Se a cena não tiver paredes internas estruturais (ex.: fachadas externas), emite aviso e renderiza normalmente sem erro. Ajuste com `--cutaway-wall-margin`, `--cutaway-ceiling-cut` e `--cutaway-keep-floating`.
- **Pixelização e paleta (`--pixel-size`, `--palette-size`)**: `--pixel-size` controla o tamanho do bloco em pixels de saída (padrão `8` no modo `pixel` e `1` nos demais; valores `> 1` aplicam a passagem de pixelização + quantização também em `hybrid` ou outros modos). `--palette-size` (`1`–`256`, padrão `32`) limita o máximo de cores do primeiro plano no modo `pixel`, quando `--pixel-size > 1`, ou sempre que informado explicitamente em qualquer modo.
- **Câmera, posição/escala do alvo e render**: `--angles` (padrão `0 90 180 270`), `--azimuth` (padrão `45.0`), `--elevation` (padrão isométrico `35.264°`), `--margin` (padrão `1.1`), `--target-offset X Y Z` e `--target-scale SX SY SZ` (deslocamento e escala do point cloud alvo — preservados junto com rotação e pontos deletados no Edit Mode até clicar em **Resetar Tudo**), `--camera-projection ortho|perspective` (`--fov`), `--resolution` (padrão `512`), `--engine auto|BLENDER_EEVEE|CYCLES|BLENDER_WORKBENCH`, `--samples`, `--save-blend <arquivo.blend>` e `--input-dir` para lotes recursivos.
