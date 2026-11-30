# Levantamento: ampliação geográfica para o Centro-Oeste (2026-11-30)

**Pergunta.** Ampliar a coleta do DF para outras unidades do Centro-Oeste permitiria um
dataset com menos classes e mais observações por classe, necessário para treinar do zero
(ablação do gating)?

**Método.** Consulta de leitura à API do iNaturalist (`/observations/species_counts`) com
os mesmos filtros de `configs/dataset.yaml` (Plantae, *research grade*, licenças cc0,
cc-by e cc-by-nc, criadas até 2026-11-23, observação identificada no nível de espécie),
seguida da mesma checagem de nativa do Cerrado (Flora e Funga do Brasil, versão 393.433,
`FloraBrasil.check`). Script: `levantamento.py`; dados: `contagens_por_especie.csv`
(espécies com ≥ 50 observações por recorte, com o status nativa/excluída/revisão).

`place_id` do iNaturalist: DF 12591, GO 12592, MT 8239, MS 7555, Goiânia 21076,
Cuiabá 21478, Campo Grande 21588.

**Calibração.** No DF, a soma das contagens da API para as 35 espécies candidatas do
`cerrado_df_v1` (3306) coincide com a do build (3303; razão 0,999): a contagem por
observação com alguma foto de licença aceita é uma boa aproximação das observações
elegíveis.

## Resultados

Espécies nativas do Cerrado com ≥ N observações elegíveis:

| Recorte | ≥ 50 | ≥ 100 | ≥ 150 | ≥ 200 | ≥ 300 | ≥ 500 |
|---|---|---|---|---|---|---|
| DF (atual) | 30 | 9 | 3 | 2 | 2 | 0 |
| DF + capitais (Goiânia, Cuiabá, Campo Grande) | 37 | 9 | 3 | 2 | 2 | 0 |
| DF + GO | 64 | 18 | 5 | 3 | 2 | 0 |
| DF + GO + MT + MS | 95 | 27 | 10 | 6 | 2 | 0 |

As 30 classes do `cerrado_df_v1` em cada recorte:

| Recorte | Soma de observações | Mediana por classe | Mínimo |
|---|---|---|---|
| DF | 2871 | 74 | 50 |
| DF + capitais | 3013 (+5%) | 84 | 50 |
| DF + GO | 3721 (+30%) | 104 | 52 |
| DF + GO + MT + MS | 4314 (+50%) | 113 | 53 |

## Conclusão

- O DF concentra a maior parte das observações elegíveis do Centro-Oeste no iNaturalist;
  as capitais quase nada acrescentam.
- Mesmo com os quatro recortes estaduais, só 10 espécies passam de 150 observações e
  6 de 200: a ampliação traz **mais classes**, não classes maiores. Um dataset de poucas
  classes com centenas de observações cada não é viável no Centro-Oeste.
- MT e MS acrescentam espécies de ambientes alagados (*Pontederia crassipes*,
  *P. azurea*, *Attalea phalerata*, *Vochysia divergens*), nativas do Cerrado pelo
  critério adotado, mas fotografadas em contexto do Pantanal.
- Por isso, e pelo custo de GPU, a ablação do gating com treino do zero foi descartada
  (ver `docs/decisoes.md`, 2026-11-30).
