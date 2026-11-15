# Streuung der End-Test-Accuracy über mehrere Trainings-Seeds (nur Golden Runs) -> Toleranz für auswertung.py
# Wird von main.py je Modell automatisch gestartet, wenn golden_streuung.json fehlt; von Hand: python golden_streuung.py <Modell>
# Ergebnis: golden_streuung.json im Ordner der Trainingskonfiguration
import json, statistics, sys
from main import run_training, result_folder, SEED, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE

SEEDS = list(range(1, 11))   # feste Seeds 1 bis 10

if __name__ == "__main__":
    model_name = sys.argv[1]   # Modell als Argument, z.B. mlp784-300-10

    accs = {}
    for seed in SEEDS:
        rows, _ = run_training(model_name, seed, None, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE)
        accs[seed] = rows[-1]["test_acc"] * 100   # End-Test-Accuracy in Prozent (steht in der letzten Zeile)
        print(f"Seed {seed}: {accs[seed]:.2f} %")

    std = statistics.stdev(accs.values())   # Standardabweichung der End-Test-Accuracy über die Seeds berechnen
    info = {"seeds": SEEDS, "test_acc_prozent": accs,
            "mittel_prozent": statistics.mean(accs.values()),
            "standardabweichung_pp": std}

    folder = result_folder(model_name, SEED, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "golden_streuung.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"Standardabweichung {std:.3f} pp, gespeichert in {folder / 'golden_streuung.json'}")
