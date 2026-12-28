# Quarto residencial em corte isométrico

Fonte original: **Residential Bedrooms (Dot3D, DPI-10 Kit, 7% pts)**, de DotProduct, sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Usei o E57 de densidade completa disponibilizado pela DotProduct na descrição do modelo. [Publicação original](https://sketchfab.com/3d-models/residential-bedrooms-dot3d-dpi-10-kit-7-pts-a0959129210a4685ad727ea0f3764e7d)

O E57 contém 91.862.216 pontos em 503 varreduras. A leitura em blocos com pye57 aplicou as poses das varreduras e usou amostragem aleatória com semente 937, resultando em 1.298.982 pontos. Selecionei o quarto com a cama grande. Cortei o teto e trechos das paredes voltadas à câmera para revelar a mobília. As cores RGB vieram do levantamento. O PLY adaptado contém 334.439 pontos e foi salvo em `dataset/raw/dotproduct_bedroom_cutaway.ply`.

## Registro do render no pipeline anterior

O comando abaixo registra a execução histórica no Blender. Para renderizar esta nuvem com o script atual, use `--input dataset/raw/dotproduct_bedroom_cutaway.ply` com o [renderizador PyVista](../render_isometric_pyvista.py).

```sh
blender -b --factory-startup --python-exit-code 1 --python dataset/render_point_clouds.py -- \
  --input dataset/raw/dotproduct_bedroom_cutaway.ply --resolution 1024 \
  --azimuth 315 --voxel-size 0.055 --pixel-size 4 --world-strength 0.75
```

O comando gera `dataset/renders/dotproduct_bedroom_cutaway.png`. A versão entregue tem o sufixo `_1024`. O render usa elevação isométrica de 35,264°, iluminação ambiente branca e Cycles em CPU com 32 amostras.

## Medições

| Etapa | Tempo | Pico de RSS |
| --- | ---: | ---: |
| Download do E57 (1,14 GB) | 45,66 s | 16,4 MiB |
| Leitura e amostragem do E57 | 6,66 s | 114,7 MiB |
| Recorte e exportação do PLY | 0,23 s | 66,2 MiB |
| Blender, da importação ao PNG | 20,88 s | 1,34 GiB |

O Blender converteu os pontos do recorte em 16.546 voxels. O PNG de 1024 × 1024 tem fundo transparente e blocos uniformes de 4 × 4 pixels.

## Versão com contorno e cores mais vivas

A versão `dataset/renders/dotproduct_bedroom_cutaway_1024_cartoon.png` usa os mesmos parâmetros geométricos. O estilo aplica contorno preto na silhueta, realces internos por contraste, saturação 1,35 antes da posterização e desliga o denoiser do Cycles. A renderização levou 15,37 s e atingiu 528,0 MiB de RSS. A saída manteve os 65.536 blocos de 4 × 4 uniformes e o alfa binário.

Cada célula ocupada de 0,055 unidade gera um voxel e recebe a cor média dos pontos que caíram nela. Para este recorte, 334.439 pontos foram agrupados em 16.546 voxels, com média de 20,2 pontos por voxel e mediana de 16. A mesma aresta é aplicada aos três eixos.

## Versão com paleta de pixel art

Para `dataset/renders/dotproduct_bedroom_pixelart_1024.png`, usei o mesmo quarto e câmera, com resolução intermediária de 256, bloco de 4 pixels, voxel de 0,07 unidade e força ambiente de 0,85. O Blender gerou 10.620 voxels em 2,04 s, com pico de RSS de 440 MiB.

Reduzi a saída para a grade efetiva de 64 × 64. Apliquei uma paleta escolhida para o quarto no pós-processamento, preservando o preto do contorno e o alfa. A ampliação por vizinho mais próximo gerou o PNG final de 1024 × 1024, com 19 cores opacas e blocos uniformes de 16 × 16. Esse ajuste de paleta foi aplicado à imagem deste quarto.

## Reconstrução de superfície com Open3D

Testei os três métodos a partir do mesmo PLY, com Open3D 0.20.0 em subprocesso e Blender 5.3.1 com Eevee. Usei redução da nuvem em células de 0,08 unidade, azimute 315°, iluminação ambiente 0,85, 32 amostras, 512 × 512 e blocos de 4 × 4. Para Poisson e Ball Pivoting, orientei as normais para a câmera.

| Método | Triângulos | Tempo total | Pico de RSS medido pelo GNU time |
| --- | ---: | ---: | ---: |
| Poisson (profundidade 8) | 38.162 | 3,59 s | 508,4 MiB |
| Ball Pivoting (raios automáticos) | 13.968 | 2,88 s | 522,7 MiB |
| Alpha Shapes (alfa automático) | 14.254 | 2,45 s | 523,8 MiB |

Os resultados estão em `dataset/renders/dotproduct_bedroom_open3d_<método>.png`. Conferi o alfa binário e a uniformidade de todos os blocos de 4 × 4. No quarto, Ball Pivoting preservou melhor os recortes. Poisson fechou parte das lacunas e arredondou alguns contornos. Alpha Shapes deixou mais furos visíveis no teste com alfa automático.
