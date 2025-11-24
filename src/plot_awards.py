import matplotlib.pyplot as plt
import os
from awards import AwardModelOptimal


def calcular_acuracias(modelo: AwardModelOptimal):

    anos = list(range(2, 11))  
    acc_normal = {}
    acc_top3 = {}

    for premio in modelo.AWARDS:
        acc_normal[premio] = []
        acc_top3[premio] = []

        for ano in anos:
            anos_treino = list(range(1, ano))

            # previsão normal (top-1)
            pred, real, ok1 = modelo.train_and_predict_one(premio, anos_treino, ano)
            acc_normal[premio].append(ok1 if real is not None else None)

            # previsão top-3
            top3, real, ok3 = modelo.train_and_predict_top3(premio, anos_treino, ano)
            acc_top3[premio].append(1 if ok3 else 0 if real is not None else None)

    return anos, acc_normal, acc_top3


def desenhar_grafico(anos, valores, titulo, caminho):

    plt.figure(figsize=(8, 4))
    plt.plot(anos, valores, marker="o", linewidth=2, markersize=7)

    plt.ylim(-0.1, 1.1)
    plt.yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    plt.xticks(anos)

    plt.xlabel("Ano", fontsize=11)
    plt.ylabel("Precisão", fontsize=11)
    plt.title(titulo, fontsize=13)
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(caminho)
    plt.close()
    print(f"Gráfico criado: {caminho}")


def main():
    print("A carregar e preparar dados...")
    modelo = AwardModelOptimal()
    modelo.load_and_engineer()

    print("A calcular precisão por prémio...")
    anos, acc_normal, acc_top3 = calcular_acuracias(modelo)

    PASTA_SAIDA = "src/models/awardsModels/plots"   
    os.makedirs(PASTA_SAIDA, exist_ok=True)

    print("A gerar gráficos...")

    for premio in modelo.AWARDS:
        valores1 = [v if v is not None else 0 for v in acc_normal[premio]]
        valores3 = [v if v is not None else 0 for v in acc_top3[premio]]

        nome_limpo = premio.replace(" ", "_")

        # gráfico de precisão normal
        desenhar_grafico(
            anos,
            valores1,
            f"Precisão Top-1: {premio}",
            f"{PASTA_SAIDA}/ACC_{nome_limpo}.png"
        )

        # gráfico de precisão top-3
        desenhar_grafico(
            anos,
            valores3,
            f"Precisão Top-3: {premio}",
            f"{PASTA_SAIDA}/TOP3_{nome_limpo}.png"
        )

    print("\nTodos os gráficos foram criados com sucesso!")


if __name__ == "__main__":
    main()
