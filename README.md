# Churn Prediction: Otimização de Modelos Ensemble com GridSearchCV

Este projeto aplica técnicas avançadas de Machine Learning para prever a rotatividade de clientes (Churn) de uma instituição bancária. O foco principal é a utilização do algoritmo **Random Forest** e a otimização de seus hiperparâmetros através do **GridSearchCV** para alcançar o melhor equilíbrio entre precisão e sensibilidade.



## 📌 Objetivo do Projeto

O objetivo deste trabalho foi desenvolver um modelo preditivo capaz de identificar clientes em risco de abandonar o banco, permitindo ações preventivas de retenção. O projeto foi estruturado para comparar um modelo inicial (Baseline) com um modelo otimizado, avaliando o ganho real de performance.

## 📊 O Dataset

O conjunto de dados utilizado foi o **Churn Modelling**, obtido via Kaggle. Ele contém informações de 10.000 clientes, incluindo:
- **Características Geográficas e Demográficas:** País, Gênero e Idade.
- **Dados Financeiros:** Score de crédito, Saldo bancário, Salário estimado e Número de produtos.
- **Variável Alvo:** `Exited` (1 para clientes que saíram, 0 para os que permaneceram).

## 🛠️ Passo a Passo do Desenvolvimento

### 1. Pré-processamento e Limpeza
- Remoção de variáveis irrelevantes que poderiam causar ruído no modelo (`RowNumber`, `CustomerId`, `Surname`).
- Tratamento de variáveis categóricas utilizando **One-Hot Encoding** para as colunas de Geografia e Gênero.
- Divisão dos dados em conjuntos de **Treino (80%)** e **Teste (20%)**, utilizando **estratificação** para manter a proporção da classe alvo em ambos os grupos.

### 2. Modelo Baseline
- Implementação de um **Random Forest Classifier** com configurações padrão.
- Esta etapa serviu como ponto de referência para medir a eficácia da otimização posterior.

### 3. Otimização de Hiperparâmetros (GridSearchCV)
Para buscar o melhor desempenho, foi definido um espaço de busca (`param_grid`) para os seguintes hiperparâmetros:
- `n_estimators`: Número de árvores na floresta.
- `max_depth`: Limite de profundidade para evitar overfitting.
- `min_samples_split`: Mínimo de amostras para ramificação.
- `criterion`: Função de medida de qualidade da divisão (Gini vs. Entropy).

Utilizamos **Validação Cruzada (Cross-Validation) com 5 dobras**, garantindo que a escolha dos parâmetros fosse robusta e não dependesse de uma divisão específica dos dados.



### 4. Avaliação de Resultados
O modelo foi avaliado utilizando:
- **Matriz de Confusão:** Para visualizar falsos positivos e falsos negativos.
- **Classification Report:** Análise de Precisão, Recall e F1-Score.
- **Acurácia:** Comparação direta entre o Baseline e o Modelo Otimizado.

## 📈 Conclusões

O processo de ajuste fino permitiu:
1. **Redução de Overfitting:** Através do controle de profundidade das árvores.
2. **Melhoria no Recall:** O modelo tornou-se mais sensível para detectar clientes que realmente estão prestes a sair (Classe 1), o que é o dado mais valioso para o negócio.
3. **Escalabilidade:** O fluxo de trabalho desenvolvido pode ser facilmente adaptado para outros algoritmos de Ensemble como XGBoost ou LightGBM.

## 💻 Tecnologias Utilizadas

- **Linguagem:** Python
- **Bibliotecas:** Pandas, NumPy, Scikit-Learn, Seaborn, Matplotlib
- **Plataforma:** Google Colab / KaggleHub

---
Desenvolvido por Rodrigo Nery - linkedin.com/in/rodrigo-nery99
