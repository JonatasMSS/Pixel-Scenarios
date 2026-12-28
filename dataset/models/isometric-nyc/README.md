# Isometric NYC

O adaptador LoRA `cannoneyed-dark-copper-flea` é o padrão de inferência do projeto Isometric NYC. Ele usa `Qwen/Qwen-Image-Edit` como modelo base. Os pesos têm 295.144.520 bytes e ficam localmente em `cannoneyed-dark-copper-flea/model.safetensors`. A configuração de treinamento acompanha esta pasta. [Documentação do autor](https://github.com/cannoneyed/isometric-nyc/blob/main/inference/README.md)

Para baixar somente o checkpoint final a partir da raiz do repositório:

```sh
curl --fail --location \
  'https://hub.oxen.ai/api/repos/cannoneyed/isometric-nyc-v02/file/55b9eaff9e93ceae2549c85ba2f10b4f/models/cannoneyed-dark-copper-flea/model.safetensors' \
  --output dataset/models/isometric-nyc/cannoneyed-dark-copper-flea/model.safetensors
```
