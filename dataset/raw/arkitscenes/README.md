# ARKitScenes — Amostra Residencial Autorizada

## Origem oficial

- **Repositório oficial:** https://github.com/apple-aiml-research/ARKitScenes (redirecionamento canônico de https://github.com/apple/ARKitScenes)
- **Documentação oficial de download:** https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md
- **Script oficial de download:** https://github.com/apple-aiml-research/ARKitScenes/blob/main/download_data.py
- **Licença oficial:** https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE
- **Publicação primária:** Baruch et al., *ARKitScenes - A Diverse Real-World Dataset for 3D Indoor Scene Understanding Using Mobile RGB-D Data*, NeurIPS 2021 Datasets and Benchmarks Track (https://openreview.net/forum?id=tjZjv_qh_CE | https://arxiv.org/abs/2111.08897)
- **Endpoint oficial dos ativos:** `https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/`

## Acesso oficial, termos e licença

- **Acesso:** download público direto autorizado pela Apple via `download_data.py` ou URLs oficiais em `docs-assets.developer.apple.com`, **sem necessidade de cadastro, credenciais, assinatura prévia ou pedido de acesso**.
- **Licença (`LICENSE` da Apple Inc., 2021):**
  - **Uso não comercial:** licença pessoal, não comercial e não exclusiva para usar, reproduzir, modificar e redistribuir mantendo o aviso de copyright/termos e sem usar marca ou endosso da Apple.
  - **Uso comercial:** o arquivo `LICENSE` também concede licença pessoal não exclusiva para uso comercial a licenciados cujos produtos/serviços (incluindo afiliadas) tenham tido **menos de 700 milhões de usuários ativos mensais** em todos os meses anteriores a agosto de 2024 (acima desse limite exige solicitação direta à Apple).

## Cobertura residencial, volume e disponibilidade de PLY

- **Cobertura residencial:** dataset capturado em **ambientes residenciais reais** (casas e apartamentos — salas de estar, quartos, cozinhas e banheiros) com sensores Apple LiDAR (iPad Pro) e, para parte das visitas, scanner laser estacionário FARO.
- **Volume oficial (verificado em `raw/metadata.csv` e `DATA.md`):**
  - **5.071** registros no `raw/metadata.csv` em **1.664** visitas (`visit_id` únicos); **4.520** em `Training` e **551** em `Validation`.
  - Subconjunto `3dod`: **5.047** varreduras (**623,4 GB** no total, conforme `DATA.md`).
  - Subconjunto `upsampling`: **2.257** varreduras.
  - Varreduras com nuvem de pontos laser FARO (`has_laser_scanner_point_clouds=True`): **3.068** registros (cada arquivo `.ply` individual do scanner FARO mede cerca de **~1,8 GB**, ex.: `416407/168483.ply` com 1.775,75 MB via `HEAD`).
- **PLY utilizável por cena única:** o ativo `mesh` do conjunto `raw` fornece `<video_id>_3dod_mesh.ply` individualmente (tipicamente **15–40 MB** por cômodo), com coordenadas XYZ (`float`) e cor RGBA (`uchar`) por vértice + faces triangulares, utilizável diretamente como nuvem de pontos colorida ou malha em Open3D e Blender sem baixar coleções massivas.

## Amostra baixada

| Campo | Valor |
| --- | --- |
| **Dataset** | ARKitScenes (`v1`, subset `raw` / `3dod`) |
| **Split (`fold`)** | `Validation` |
| **ID da cena (`video_id`)** | `42445021` (`visit_id`: `421380`, `sky_direction`: `Left`) |
| **Tipo de cena** | Interior residencial — **sala de estar** (*living room*), confirmada pela anotação oficial com 5 móveis: `sofa`, `tv_monitor`, `cabinet`, `table` e `chair` |
| **Arquivo PLY (malha oficial)** | `42445021_3dod_mesh.ply` |
| **URL oficial do PLY** | https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation/42445021/42445021_3dod_mesh.ply |
| **Arquivo PLY (nuvem XYZ/RGB derivada)** | `42445021_3dod_pointcloud.ply` (derivação sem perdas dos vértices coloridos da malha oficial) |
| **Arquivo de anotação** | `42445021_3dod_annotation.json` (6.256 bytes) |
| **URL oficial da anotação** | https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation/42445021/42445021_3dod_annotation.json |
| **Formato (malha oficial)** | PLY binário (`binary_little_endian 1.0`, gerado por VCGLIB): `float x, y, z`, `uchar red, green, blue, alpha` + `element face` (triângulos) |
| **Formato (nuvem derivada)** | PLY binário (`binary_little_endian 1.0`, sem faces): `float x, y, z`, `uchar red, green, blue` |
| **Tamanho em disco (malha oficial)** | **17.140.337 bytes** (**16,35 MiB**) |
| **SHA-256 (malha oficial)** | `19b9053dc80e8cf12be494acefb38087619e85f348586665dc555b7f62f0dd20` |
| **Tamanho em disco (nuvem derivada)** | **6.429.997 bytes** (**6,13 MiB**) |
| **SHA-256 (nuvem derivada)** | `b16ca1fbfb9c712fd1fdb1cf62ed047e4199cb6cfeedce44253d3fec2a4b2c64` |

### Metadados da linha em `raw/metadata.csv`

```csv
video_id,visit_id,sky_direction,fold,has_laser_scanner_point_clouds,is_in_upsampling,is_in_threedod
42445021,421380,Left,Validation,True,True,True
```

### Nuvem FARO oficial vs. nuvem XYZ/RGB derivada

Para o `visit_id=421380` (cena `42445021`), o mapeamento oficial (`raw/laser_scanner_point_clouds/laser_scanner_point_clouds_mapping.csv`) lista três arquivos `.ply` de varredura a laser FARO, verificados via `HTTP HEAD` em `https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/laser_scanner_point_clouds/421380/`:

- `170107.ply` — `1.770,34 MiB` (~1,73 GiB)
- `170108.ply` — `1.796,76 MiB` (~1,75 GiB)
- `170177.ply` — `1.770,34 MiB` (~1,73 GiB)

Como cada varredura FARO individual tem ~1,77 GiB (~5,21 GiB para a visita completa), os arquivos FARO não foram baixados para evitar volume massivo no repositório. Para entregar diretamente o formato de nuvem de pontos pura `XYZ/RGB` (compatível com o padrão de `dataset/raw/dotproduct_bedroom_cutaway.ply`), geramos `42445021_3dod_pointcloud.ply` por **extração binária sem perdas** a partir da tabela de vértices de `42445021_3dod_mesh.ply`:

- Mantidos exatamente os **428.647 vértices** originais (`float32 x, y, z` + `uint8 red, green, blue`), sem reamostragem, quantização ou transformação de coordenadas.
- Removidos apenas o canal `alpha` e a seção `element face` (`790.900` triângulos).
- A malha oficial original `42445021_3dod_mesh.ply` permanece intacta ao lado da nuvem derivada.

## Verificações executadas

1. **Cabeçalho PLY (`42445021_3dod_mesh.ply`):** validado `format binary_little_endian 1.0`, `element vertex 428647`, `element face 790900`, propriedades `x, y, z` (`float`) e `red, green, blue, alpha` (`uchar`).
2. **Open3D 0.20.0 (`.venv/bin/python`) — `42445021_3dod_mesh.ply`:**
   - `read_point_cloud`: **428.647 pontos**, `has_colors=True` `(428647, 3)`, 100% finitos (sem `NaN`/`Inf`), RGB normalizado mín `[0.0, 0.0, 0.0]`, máx `[1.0, 1.0, 1.0]`, média `[0.497, 0.478, 0.407]`, desvio-padrão `[0.251, 0.233, 0.218]`.
   - Bounding box (metros): mín `[-2.100, -1.155, -1.725]`, máx `[3.255, 7.563, 1.035]`, extensão **`5,355 m × 8,718 m × 2,760 m`** (pé-direito compatível com sala residencial).
   - `read_triangle_mesh`: **428.647 vértices**, **790.900 triângulos**, `has_vertex_colors=True`.
3. **Open3D 0.20.0 — `42445021_3dod_pointcloud.ply` (nuvem derivada):**
   - `read_point_cloud`: **428.647 pontos**, `triangles=0`, `has_colors=True`, correspondência exata (`atol=0, rtol=0`) em coordenadas XYZ e cores RGB com `42445021_3dod_mesh.ply`.
4. **PyVista (`.venv/bin/python`) — `42445021_3dod_pointcloud.ply`:**
   - `pv.read`: `n_points=428.647`, `n_cells=428.647`, `point_data=['RGB']`.
5. **Blender 5.3.1 (`bpy.ops.wm.ply_import`):**
   - `42445021_3dod_mesh.ply`: importado sem erros em `229,79 ms` (`428.647` vértices, `790.900` polígonos, atributo `Col` `POINT`/`FLOAT_COLOR`).
   - `42445021_3dod_pointcloud.ply`: importado sem erros em `22,20 ms` (`428.647` vértices, `0` polígonos, atributo `Col` `POINT`/`FLOAT_COLOR`).

## Reprodução do download seletivo

Via `curl` direto ou pelo `download_data.py` oficial:

```sh
python3 download_data.py raw --split Validation --video_id 42445021 \
  --raw_dataset_assets mesh annotation --download_dir dataset/raw/arkitscenes
```
