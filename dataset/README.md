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
