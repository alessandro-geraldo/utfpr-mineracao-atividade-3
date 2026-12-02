# Atividade 3 — Mineração de Dados | UTFPR

**Aluno:** Alessandro Geraldo dos Santos

## Objetivo
Comparar três modelos de regressão SVR para prever o preço de venda de imóveis (`SalePrice`): todos os atributos, Forward Selection e PCA.

## Dados e execução
1. Baixe o ZIP original em [House Prices — Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), após aceitar as regras.
2. Abra [atividade_3_svr.ipynb](https://colab.research.google.com/github/alessandro-geraldo/utfpr-mineracao-atividade-3/blob/master/atividade_3_svr.ipynb) no Google Colab.
3. Execute as células em ordem, enviando o ZIP quando solicitado. A seleção progressiva pode levar vários minutos.

Dependências: Python, pandas, numpy, matplotlib, seaborn e scikit-learn (com suporte a `OneHotEncoder(sparse_output=False)`). Os dados originais não são incluídos no repositório.

## Metodologia
- 1.460 imóveis, 81 colunas; exclusão de `Id`, separação de `SalePrice` e conversão de `MSSubClass` em categoria.
- Divisão 80/20 (`random_state=42`): 1.168 registros de treino e 292 de teste.
- Imputação pela mediana para numéricas; categoria de ausência ou moda para categóricas; One-Hot Encoding e StandardScaler para numéricas. O pré-processamento é ajustado no treino.
- SVR com kernel RBF, C=10, epsilon=0,1, gamma=scale e padronização do alvo durante o ajuste.
- Forward Selection: 15 variáveis originais, seleção por MAE em validação cruzada de três partições, com pré-processamento dentro das partições.
- PCA: mínimo de 95% da variância, ajustado no treino.

## Resultados no teste

| Modelo | Atributos/componentes | MAE (US$) | MSE (US$²) | RMSE (US$) | Ajuste final (s) |
|---|---:|---:|---:|---:|---:|
| SVR completo | 314 | 17.580,90 | 984.097.442,31 | 31.370,33 | 0,2293 |
| Forward Selection | 55 | 17.979,73 | 742.176.987,58 | 27.242,93 | 0,1949 |
| PCA | 82 | 18.702,42 | 1.139.326.019,70 | 33.753,90 | 1,8596 |

## Conclusão
O SVR completo obteve o menor MAE. O Forward Selection apresentou menor MSE e RMSE, com redução de 82,48% dos atributos processados. O PCA preservou 95,11% da variância com 82 componentes, mas apresentou erros superiores. A seleção progressiva levou 359,32 s na execução original, tempo não incluído no ajuste final. Os resultados dependem da divisão adotada e dos hiperparâmetros não otimizados; não demonstram superioridade universal de uma técnica.

## Arquivos
- `atividade_3_svr.ipynb`: implementação dos experimentos.
- `resultados/`: gráficos e métricas exportados pelo notebook (após publicação da pasta).

