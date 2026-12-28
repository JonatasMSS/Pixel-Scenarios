# Teste isométrico da casa de Rosedown

Os comandos abaixo registram testes históricos no Blender. O [renderizador PyVista](../render_isometric_pyvista.py) atual usa `dataset/raw/rosedown_house.ply` como entrada padrão.

A entrada vem da nuvem pública da casa principal de Rosedown, publicada pela Louisiana State University sob CC0. O levantamento combina escaneamento a laser terrestre e fotogrametria aérea. O projeto foi liderado por Brendan Harmon e Nicholas Serrano. [Projeto Rosedown](https://xyz.cct.lsu.edu/rosedown/)

Usei os níveis 0 a 2 do octree Potree publicado no visualizador. Esses 21 nós forneceram 233.954 pontos RGB do levantamento de 77.002.902 pontos. Converti os dados para PLY binário, mantendo a escala e removendo a translação global das coordenadas. [Visualizador da casa](https://xyz.cct.lsu.edu/data/rosedown/house.html)

- Entrada usada em `dataset/raw/rosedown_house.ply` (3.509.490 bytes).
- Saída em `dataset/renders/rosedown_house_512.png` (16.213 bytes).
- Blender 5.3.1, Cycles em CPU, Intel Core i5-1135G7, 32 amostras.
- Câmera a 225° de azimute e 35,264° de elevação. Aresta do voxel de 0,32 unidade, 31.165 voxels. PNG RGBA de 512 × 512 com blocos de 4 × 4 e transparência binária.

| Etapa medida | Tempo de parede | Pico de RSS |
| --- | ---: | ---: |
| Download dos arquivos e do intervalo do octree (17,4 MB) | 12,30 s | 14,9 MiB |
| Conversão para PLY | 0,17 s | 45,4 MiB |
| Processo completo do Blender | 4,77 s | 773,2 MiB |

Dentro do Blender, a importação e a voxelização levaram 0,256 s, a construção da malha levou 0,118 s e a configuração de câmera, luz e compositor levou 0,030 s. A chamada de renderização, composição e gravação consumiu cerca de 3,9 s, estimados pelo tempo restante do script após descontar essas etapas. O processo Blender registrou 28,21 s de CPU somada entre as threads. Os picos de RSS são por etapa e os tempos excluem a busca e os testes de enquadramento.

```sh
blender -b --factory-startup --python-exit-code 1 --python dataset/render_point_clouds.py -- \
  --input dataset/raw/rosedown_house.ply --resolution 512 --azimuth 225 \
  --voxel-size 0.32 --pixel-size 4 --world-strength 0.6
```

O comando gera `dataset/renders/rosedown_house.png`. A cópia deste teste recebeu o sufixo `_512`.

## Render em 1024 × 1024

Repeti o render com `--resolution 1024 --pixel-size 8`, mantendo os demais parâmetros e os 31.165 voxels. O processo do Blender levou 17,66 s e atingiu 1.450.340 KiB de RSS (1,38 GiB). Validei a transparência binária e os blocos uniformes de 8 × 8 em `dataset/renders/rosedown_house_1024.png` (32.260 bytes).

## Interior da sala de jantar

O arquivo `dataset/raw/rosedown_dining_cutaway.ply` vem da captura colorida da sala de jantar publicada pela Louisiana State University sob CC0. Extraí 572.374 pontos dos níveis 0 a 2 do octree Potree, mantive a escala local e recortei o teto e as duas laterais voltadas à câmera. O PLY resultante contém 337.264 pontos. [Projeto e licença](https://xyz.cct.lsu.edu/rosedown/) · [Captura da sala](https://xyz.cct.lsu.edu/data/rosedown/dining-room.html)

A prévia `dataset/renders/rosedown_dining_cutaway_512.png` usa Ball Pivoting com redução da nuvem de 0,075 unidade e normais orientadas para a câmera. Usei azimute 225°, estilo Cartoon, 512 × 512, blocos de 4 × 4, luz ambiente de 1,4 e 32 amostras.
