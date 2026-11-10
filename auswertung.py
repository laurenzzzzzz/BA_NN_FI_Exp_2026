# Auswertung: Sammeltabelle und Ergebnisklassen je Kampagne
# Liest nur gespeicherte Dateien, rechnet keinen Lauf neu -> Toleranz ändern und einfach neu auswerten
#
# Aufruf:
#   python auswertung.py ergebnisse/<Trainingskonfiguration>              -> alle Kampagnen darunter + uebersicht.csv
#   python auswertung.py ergebnisse/<Trainingskonfiguration>/<Kampagne>   -> nur diese Kampagne
import csv, json, math, sys
from pathlib import Path

TOLERANZ_PP = 1.0   # VORLÄUFIG: so viele Prozentpunkte darf die End-Test-Accuracy unter der des Golden Runs liegen (noch festzulegen)
Z = 1.96            # 95 % Konfidenz für das Wilson-Intervall
KLASSEN = ("Maskiert", "Toleriert", "Degradiert", "Abbruch")


# Dateien lesen
def read_rows(path):
    # Loss je Iteration und Test-Accuracy je Epoche aus einer modelleval-CSV
    losses, accs = [], {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            losses.append(float(r["loss"]))
            if r["test_acc"] != "":
                accs[int(r["epoch"])] = float(r["test_acc"])
    return losses, accs

def read_injections(path):
    # Injektionen je Iteration zusammenfassen (Orte E/F bei Stuck-at: zwei Einträge je Iteration, vor Forward und nach Update)
    # Rückgabe: Anzahl Iterationen mit Injektion, davon wirkungslos (Wert vorher = nachher in allen Einträgen der Iteration)
    je_iteration = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            schluessel = (int(r["epoch"]), int(r["iteration"]))
            unveraendert = float(r["vorher"]) == float(r["nachher"])   # als Zahl vergleichen (0.0 == -0.0)
            je_iteration[schluessel] = je_iteration.get(schluessel, True) and unveraendert
    return len(je_iteration), sum(je_iteration.values())

def read_golden(config_ordner):
    # Golden Run der Trainingskonfiguration: Loss, Test-Accuracy und Prüfsumme des Endmodells
    loss, acc = read_rows(config_ordner / "golden" / "golden_modelleval.csv")
    info = json.loads((config_ordner / "golden" / "golden_lauf.json").read_text())
    return {"loss": loss, "acc": acc, "hash": info["model_hash"]}


# Einordnung
def bitgruppe(bit):
    if bit == 31:
        return "vorzeichen"
    if 23 <= bit <= 30:
        return "exponent"
    return "mantisse"

def ergebnisklasse(f_loss, f_acc, f_hash, golden):
    # Prüfreihenfolge: Abbruch -> Maskiert -> Toleriert / Degradiert
    if not math.isfinite(f_loss[-1]):                                                 # Lauf mit NaN/Inf abgebrochen
        return "Abbruch"
    if f_loss == golden["loss"] and f_acc == golden["acc"] and f_hash == golden["hash"]:  # Loss, Test-Accuracy und Endmodell bitgleich
        return "Maskiert"
    letzte = max(golden["acc"])
    if round((golden["acc"][letzte] - f_acc[letzte]) * 100, 6) <= TOLERANZ_PP:      # höchstens um die Toleranz schlechter (besser zählt immer als toleriert); round gegen Rundungsrest
        return "Toleriert"
    return "Degradiert"

def wilson(k, n, z=Z):
    # Wilson-Intervall für einen Anteil k/n (auch bei Anteilen nahe 0 oder 1 brauchbar)
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    mitte = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    breite = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mitte - breite, mitte + breite


# Auswertung eines Laufs: eine Zeile der Sammeltabelle
def evaluate_run(lauf_ordner, golden):
    name = lauf_ordner.name
    info = json.loads((lauf_ordner / f"{name}_lauf.json").read_text())
    f_loss, f_acc = read_rows(lauf_ordner / f"{name}_modelleval.csv")
    injektionen, wirkungslos = read_injections(lauf_ordner / f"{name}_injektionen.csv")

    letzte = max(golden["acc"])
    abgebrochen = not math.isfinite(f_loss[-1])
    end_acc = None if abgebrochen else f_acc[letzte]
    erste_abw = next((i for i, (a, b) in enumerate(zip(f_loss, golden["loss"])) if a != b), None)   # erste fortlaufende Iteration mit anderem Loss
    endliche = [abs(a - b) for a, b in zip(f_loss, golden["loss"]) if math.isfinite(a)]

    return {"name": name, "ort": info["fehlerklasse"], **info["fehler"],
            "startschritt": info["startschritt"], "startphase": info["phase"],
            "bitgruppe": bitgruppe(info["fehler"]["bit_pos"]), "seed": info["seed"],
            "injektions_iterationen": injektionen, "davon_wirkungslos": wirkungslos,
            "abgebrochen": abgebrochen, "abbruch_schritt": len(f_loss) - 1 if abgebrochen else "",
            "erste_abweichung": "" if erste_abw is None else erste_abw,
            "max_abs_dloss": max(endliche) if endliche else 0.0,
            "end_acc": "" if end_acc is None else end_acc, "golden_acc": golden["acc"][letzte],
            "delta_acc_pp": "" if end_acc is None else round((golden["acc"][letzte] - end_acc) * 100, 6),
            "modell_bitgleich": info["model_hash"] == golden["hash"],
            "klasse": ergebnisklasse(f_loss, f_acc, info["model_hash"], golden)}


# Auswertung einer Kampagne: sammeltabelle.csv und zusammenfassung.csv im Kampagnenordner
def evaluate_campaign(kampagnen_ordner, golden):
    kampagne = json.loads((kampagnen_ordner / "kampagne.json").read_text())
    zeilen, fehlend = [], []
    for name in kampagne["fehler"]:                                  # nur Läufe, die laut kampagne.json dazugehören
        lauf_ordner = kampagnen_ordner / name
        if not (lauf_ordner / f"{name}_lauf.json").exists():         # lauf.json wird erst nach dem Training geschrieben
            fehlend.append(name)
            continue
        zeilen.append(evaluate_run(lauf_ordner, golden))

    # Sammeltabelle: eine Zeile je Fehlerlauf (Spalten = Vereinigung aller Felder, fehlende bleiben leer)
    spalten = []
    for z in zeilen:
        spalten += [k for k in z if k not in spalten]
    with open(kampagnen_ordner / "sammeltabelle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=spalten, restval="")
        w.writeheader()
        w.writerows(zeilen)

    # Zusammenfassung: Anteil je Klasse mit Wilson-Intervall
    n = len(zeilen)
    zusammenfassung = []
    for klasse in KLASSEN:
        k = sum(z["klasse"] == klasse for z in zeilen)
        unten, oben = wilson(k, n)
        zusammenfassung.append({"klasse": klasse, "n": n, "anzahl": k, "anteil": k / n if n else float("nan"),
                                "ki_unten": unten, "ki_oben": oben})
    with open(kampagnen_ordner / "zusammenfassung.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zusammenfassung[0]))
        w.writeheader()
        w.writerows(zusammenfassung)

    print(f"{kampagnen_ordner.name}: {n} von {kampagne['anzahl']} Läufen ausgewertet"
          + (f", {len(fehlend)} fehlen noch" if fehlend else ""))
    return kampagne, zusammenfassung


def auswerten(pfad):
    pfad = Path(pfad)
    if (pfad / "kampagne.json").exists():                            # Pfad ist ein einzelner Kampagnenordner
        golden = read_golden(pfad.parent)
        evaluate_campaign(pfad, golden)
        return

    # Pfad ist eine Trainingskonfiguration: alle Kampagnen darunter + Übersicht über alle Kampagnen
    golden = read_golden(pfad)
    uebersicht = []
    for kampagnen_ordner in sorted(p for p in pfad.iterdir() if (p / "kampagne.json").exists()):
        kampagne, zusammenfassung = evaluate_campaign(kampagnen_ordner, golden)
        einstellungen = {k: v for k, v in kampagne.items() if k not in ("fehler", "anzahl")}   # Einstellungen der Ziehung ohne Fehlerliste
        einstellungen["geplant"] = kampagne["anzahl"]                        # umbenannt, sonst Namenskonflikt mit "anzahl" je Klasse
        for zeile in zusammenfassung:
            uebersicht.append({"kampagne": kampagnen_ordner.name, **einstellungen, **zeile})
    if uebersicht:
        with open(pfad / "uebersicht.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(uebersicht[0]))
            w.writeheader()
            w.writerows(uebersicht)
    print(f"Toleranz {TOLERANZ_PP} Prozentpunkte")


if __name__ == "__main__":
    auswerten(sys.argv[1])