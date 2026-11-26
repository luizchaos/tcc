# Dados

Os scripts e notebooks esperam o arquivo **`dados_ouvidoria.csv`** nesta pasta.

O arquivo não é versionado (é grande e está no `.gitignore`). Ele contém as manifestações registradas na Ouvidoria Geral do Estado de Pernambuco.

## Formato esperado

- Separador: `;`
- Codificação: `UTF-8`
- Colunas usadas no projeto:

| Coluna          | Descrição                                                 |
|-----------------|-----------------------------------------------------------|
| `DATA_PERGUNTA` | Data em que a manifestação foi registrada                 |
| `TIPO`          | Tipo da manifestação (Solicitação, Reclamação, Denúncia…) |
| `ORGAO`         | Órgão estadual responsável                                |
| `ASSUNTO`       | Assunto da manifestação                                   |
