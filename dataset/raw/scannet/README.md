# ScanNet — Bloqueio de Acesso Oficial e Referência Primária

> **Status do download:** **Bloqueado por requisito oficial de autorização.** Nenhum arquivo de dados do ScanNet foi baixado, nenhuma solicitação foi enviada em nome do usuário e nenhum mecanismo de acesso foi contornado.

## Origem oficial

- **Site oficial:** http://www.scan-net.org/
- **Repositório oficial (código e documentação):** https://github.com/ScanNet/ScanNet
- **Changelog oficial:** http://www.scan-net.org/changelog
- **Termos de Uso (PDF oficial):** http://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf (também referenciado em http://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf)
- **Publicação primária:** Dai et al., *ScanNet: Richly-annotated 3D Reconstructions of Indoor Scenes*, CVPR 2017 (https://arxiv.org/abs/1702.04405)

## Motivo do bloqueio (acesso oficial)

O download dos dados do ScanNet exige aprovação manual prévia pelos mantenedores:

1. Preencher e assinar o formulário oficial **ScanNet Terms of Use** (`ScanNet_TOS.pdf`) informando nome, e-mail institucional, nome e e-mail do orientador/PI, afiliação, assinatura e data.
2. Enviar o termo assinado a partir de um **endereço de e-mail institucional** para `scannet@googlegroups.com`.
3. Aguardar aprovação (segundo o `README.md` oficial, o retorno costuma ocorrer em até uma semana) para receber o script oficial `download-scannet.py` e as instruções/credenciais de acesso.

## Termos de uso e licença

Conforme o texto do `ScanNet_TOS.pdf` oficial (Princeton University e Stanford University):

- **Uso permitido:** estritamente **pesquisa não comercial e fins educacionais** (*non-commercial research and educational purposes*).
- **Redistribuição:** proibida ao público; o pesquisador só pode compartilhar acesso com colegas/associados de pesquisa que previamente concordem com os mesmos termos.
- **Entidades comerciais:** funcionários de empresas com fins lucrativos vinculam o empregador aos mesmos termos (permanecendo restritos a pesquisa não comercial/educacional).
- **Garantias e revogação:** fornecido sem garantias; Stanford e Princeton reservam-se o direito de encerrar o acesso a qualquer momento.
- **Código do repositório:** o código em `ScanNet/ScanNet` usa licença **MIT**, mas o conjunto de dados permanece sob o `ScanNet_TOS.pdf`.

## Cobertura residencial e volume

- **Escala oficial (ScanNet v2):**
  - **1.513** varreduras RGB-D anotadas distribuídas em **707** espaços internos distintos (`scannetv2_train.txt`: 1.201 varreduras; `scannetv2_val.txt`: 312 varreduras) + **100** varreduras de teste (`scannetv2_test.txt`) = **1.613** varreduras no total, somando ~2,5 milhões de quadros RGB-D.
- **Interiores residenciais:** o dataset é misto (inclui escritórios, salas de aula e espaços públicos), mas possui ampla presença de ambientes residenciais rotulados na taxonomia oficial de tipos de cena (incluindo *Apartment*, *Bedroom / Hotel*, *Living room / Lounge*, *Kitchen* e *Bathroom*).
- **Volume em disco:** o conjunto completo com fluxos RGB-D brutos (`.sens`) ultrapassa **1,2–1,3 TB** (e pode passar de 2 TB com projeções 2D adicionais). Entretanto, o script oficial permite baixar seletivamente uma única varredura (`sceneXXXX_XX`) ou apenas os arquivos `.ply` reconstruídos (poucos MB por cena), evitando baixar o acervo inteiro.

## Disponibilidade de PLY utilizável

Cada varredura (`scene<spaceId>_<scanId>`, formato `scene%04d_%02d`) disponibiliza arquivos `.ply` binários com eixo `+Z` para cima:

- `<scanId>_vh_clean.ply` — malha de superfície reconstruída de alta resolução com cor RGB por vértice.
- `<scanId>_vh_clean_2.ply` — malha reconstruída limpa e decimada usada nas anotações semânticas (cor RGB por vértice; ideal como amostra leve utilizável tanto como malha quanto como nuvem de pontos colorida em Open3D/Blender).
- `<scanId>_vh_clean_2.labels.ply` — visualização da segmentação semântica colorida por rótulos NYU40 (inclui propriedade PLY `label`).

## Como concluir o download após aprovação

Depois de obter `download-scannet.py` por meio do fluxo oficial, baixe apenas o PLY colorido de uma cena residencial específica para esta pasta (evitando baixar `.sens` ou a coleção completa), por exemplo:

```sh
python3 download-scannet.py -o dataset/raw/scannet --id <sceneXXXX_XX> --type _vh_clean_2.ply
```
