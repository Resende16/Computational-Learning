# Estrutura do Projeto

##  **Estrutura do Projeto**

### **`dataset/`**
Contém os dados brutos do projeto relacionados a estatísticas de basquete/esporte:
- `awards_players.csv` - Prêmios recebidos por jogadores
- `coaches.csv` - Dados dos treinadores
- `players_teams.csv` - Relação jogadores-times
- `players.csv` - Estatísticas dos jogadores
- `series_post.csv` - Dados de séries pós-temporada
- `teams_post.csv` - Dados de times na pós-temporada
- `teams.csv` - Dados dos times
- `season-11/` - Dados específicos da temporada 11

### **`src/`**
Código-fonte principal do projeto:
- **`models/`** - Modelos de machine learning:
  - `awards/` - Modelos de previsão de prêmios
  - `coaches/` - Modelos relacionados a treinadores
  - `rankModels/` - Modelos de ranking/classificação
- **`processData/`** - Scripts de processamento de dados
- **`data_imputation/`** - Imputação de dados faltantes
- Notebooks Jupyter para análise, limpeza e predição de dados
- Scripts utilitários (`utils.py`, `plot.py`, etc.)

### **`processDataSet/`**
Dados processados/intermediários gerados a partir do dataset original (outputs de coaches, players, teams)

### **`predictions/`**
Previsões geradas pelos modelos:
- `predictions_year_2025.csv` - Previsões para 2025
- `season-11-coaches.csv` - Previsões de coaches para temporada 11

### **`results/`**
Resultados e métricas dos modelos:
- Parâmetros otimizados (`best_params_global.csv`)
- Resumos de MAE (Mean Absolute Error)
- Correlações de ranking
- Subpasta `corr/` com correlações por ano

### **`plots/`**
Gráficos e visualizações geradas durante análises

### **`correlation_matrices/`**
Matrizes de correlação entre variáveis do dataset

### **Arquivos raiz**
- `README.md` - Documentação do projeto
- `requirements.txt` - Dependências Python do projeto

**Objetivo do Projeto:** Sistema de machine learning para prever rankings, prêmios e desempenho de times/jogadores/treinadores usando dados históricos de temporadas esportivas.

## 🚀 Como Executar o Projeto

### **Pré-requisitos**
- Python 3.x instalado
- Ambiente virtual (recomendado)
### **Instalação de Dependências**
- pip install -r requirements.txt
### Executar os modelo para previsão de rankings do ano 11
- python src/main.py