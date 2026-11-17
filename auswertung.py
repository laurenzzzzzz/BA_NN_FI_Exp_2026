# Auswertung: Sammeltabelle und Ergebnisklassen je Kampagne
# Liest nur gespeicherte Dateien, rechnet keinen Lauf neu
# Standardabweichung fehlerfreier Läufe kommt aus golden_streuung.json, daraus die Toleranz
#
# Aufruf:
#   python auswertung.py                                                  -> wie ergebnisse/, also alle Trainingskonfigurationen
#   python auswertung.py ergebnisse/                                      -> jede Trainingskonfiguration darunter einzeln
#   python auswertung.py ergebnisse/<Trainingskonfiguration>              -> alle Kampagnen darunter + uebersicht.csv + alle_laeufe.csv
#   python auswertung.py ergebnisse/<Trainingskonfiguration>/<Kampagne>   -> nur diese Kampagne
import csv, json, math, sys
from pathlib import Path

Z = 1.96            # 95 % Konfidenz für das Wilson-Intervall
KLASSEN = ("Maskiert", "Toleriert", "Degradiert", "Abbruch")
FAKTOR_TOLERANZ = 2  # Toleranz = so viele Standardabweichungen der End-Test-Accuracy fehlerfreier Läufe über die Seeds


# ===== Dateien lesen =====

# Loss je Iteration und Test-Accuracy je Epoche aus einer modelleval-CSV
def read_rows(path):
    losses, accs = [], {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            losses.append(float(r["loss"]))
            if r["test_acc"] != "":
                accs[int(r["epoch"])] = float(r["test_acc"])
    return losses, accs

# Injektionen je Iteration zusammenfassen (Orte E/F bei Stuck-at: zwei Einträge je Iteration, vor Forward und nach Update)
def read_injections(path):
    # Rückgabe: Anzahl Iterationen mit Injektion, davon wirkungslos (Wert vorher = nachher in allen Einträgen der Iteration)
    je_iteration = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            schluessel = (int(r["epoch"]), int(r["iteration"]))
            unveraendert = float(r["vorher"]) == float(r["nachher"])   # als Zahl vergleichen (0.0 == -0.0)
            je_iteration[schluessel] = je_iteration.get(schluessel, True) and unveraendert
    return len(je_iteration), sum(je_iteration.values())

# Golden Run der Trainingskonfiguration (Loss, Test-Accuracy, Prüfsumme des Endmodells) -> für Maskiert
def read_golden(config_ordner):
    loss, acc = read_rows(config_ordner / "golden" / "golden_modelleval.csv")
    info = json.loads((config_ordner / "golden" / "golden_lauf.json").read_text())
    streuung = config_ordner / "golden_streuung.json"
    if not streuung.exists():
        sys.exit(f"{streuung} fehlt: erst golden_streuung.py ausführen")
    s = json.loads(streuung.read_text())
    toleranz = math.ceil(round(FAKTOR_TOLERANZ * s["standardabweichung_pp"] * 100, 6)) / 100   # auf 0,01 aufgerundet
    return {"modell": info["model_name"], "loss": loss, "acc": acc, "hash": info["model_hash"], "toleranz": toleranz}


# ===== Einordnung =====

def bitgruppe(bit):
    # Bitgruppe einer Bitposition (muss zu BIT_GROUPS in main.py passen)
    if bit == 31:
        return "vorzeichen"
    if 23 <= bit <= 30:
        return "exponent"
    return "mantisse"

def ergebnisklasse(f_loss, f_acc, f_hash, golden):
    # Prüfreihenfolge: Abbruch -> Maskiert -> Toleriert / Degradiert
    if not math.isfinite(f_loss[-1]):                                                     # Lauf mit NaN/Inf abgebrochen
        return "Abbruch"
    if f_loss == golden["loss"] and f_acc == golden["acc"] and f_hash == golden["hash"]:  # Loss, Test-Accuracy und Endmodell bitgleich
        return "Maskiert"
    letzte = max(golden["acc"])
    if round((golden["acc"][letzte] - f_acc[letzte]) * 100, 6) <= golden["toleranz"]:     # höchstens um die Toleranz schlechter als der Golden Run (besser zählt als toleriert)
        return "Toleriert"
    return "Degradiert"

def wilson(k, n, z=Z):
    # Wilson-Intervall für einen Anteil k/n (auch bei Anteilen nahe 0 oder 1 brauchbar)
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    mitte = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    breite = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, mitte - breite), min(1.0, mitte + breite)   # auf 0 ... 1 begrenzen


# ===== Auswertung =====

# Auswertung eines Laufs: eine Zeile der Sammeltabelle
def evaluate_run(lauf_ordner, golden):
    name = lauf_ordner.name  # Ordnername = Fehlername
    info = json.loads((lauf_ordner / f"{name}_lauf.json").read_text())  # Fehlerfelder, Startschritt, Phase, Seed, Prüfsumme Endmodell
    f_loss, f_acc = read_rows(lauf_ordner / f"{name}_modelleval.csv")  # Loss je Iteration, Test-Accuracy je Epoche des Fehlerlaufs
    injektionen, wirkungslos = read_injections(lauf_ordner / f"{name}_injektionen.csv")  # Iterationen mit Injektion, davon ohne Wertänderung

    letzte = max(golden["acc"])  # Nummer der letzten Epoche (End-Test-Accuracy) aus Dictionary mittels max
    abgebrochen = not math.isfinite(f_loss[-1])  # -1 = letzte Element; ist letzter Loss NaN/Inf -> Training abgebrochen
    end_acc = None if abgebrochen else f_acc[letzte]  # bei Abbruch gibt es keine End-Test-Accuracy

    # erste Iteration (fortlaufend über alle Epochen), in der Loss vom Golden Run abweicht; None = Loss überall gleich
    erste_abw = next((i for i, (a, b) in enumerate(zip(f_loss, golden["loss"])) if a != b), None)   # erste fortlaufende Iteration mit anderem Loss
    # Betrag der Loss-Abweichung je Iteration, NaN/Inf ausgelassen (sonst wäre das Maximum immer NaN/Inf)
    endliche = [abs(a - b) for a, b in zip(f_loss, golden["loss"]) if math.isfinite(a)]

    return {"name": name,  # Fehlername = Ordnername des Laufs
            "ort": info["fehlerklasse"],  # Fehlerort, z.B. WeightFault, PostActivationFault
            **info["fehler"],  # alle Felder des Fehlers: mode, prob, epoch, iteration, layer, k/dim1/dim2/dim3/sample_in_batch, bit_pos
            "startschritt": info["startschritt"],  # fortlaufender Trainingsschritt, ab dem Fehler wirkt
            "startphase": info["phase"],  # WSD-Phase des Startschritts (warmup, stable, decay)
            "bitgruppe": bitgruppe(info["fehler"]["bit_pos"]),  # Vorzeichen, Exponent oder Mantisse, aus Bitposition
            "seed": info["seed"],  # Trainings-Seed (gleich dem des Golden Runs)
            "injektions_iterationen": injektionen,  # in wie vielen Iterationen injiziert wurde
            "davon_wirkungslos": wirkungslos,  # davon Iterationen in denen Wert unverändert blieb (Bit stand schon so)
            "FIaktiviert": injektionen > wirkungslos,  # mindestens eine Injektion hat den Wert verändert (sonst ruhender Fehler)
            "abgebrochen": abgebrochen,  # True = letzter Loss NaN/Inf
            "abbruch_schritt": len(f_loss) - 1 if abgebrochen else "",  # Schritt des Abbruchs (letzter Eintrag im Loss), sonst leer
            "erste_abweichung": "" if erste_abw is None else erste_abw,  # erster Schritt mit anderem Loss als im Golden Run, leer = nie
            "max_abs_dloss": max(endliche) if endliche else 0.0,  # größte Loss-Abweichung zum Golden Run (ohne NaN/Inf)
            "end_acc": "" if end_acc is None else end_acc,  # End-Test-Accuracy des Fehlerlaufs leer bei Abbruch
            "golden_acc": golden["acc"][letzte],  # End-Test-Accuracy des Golden Runs
            "delta_acc_pp": "" if end_acc is None else round((golden["acc"][letzte] - end_acc) * 100, 6),          # Abstand zum Golden Run entscheidet ob toleriert oder degradiert
            "modell_bitgleich": info["model_hash"] == golden["hash"],  # Prüfsumme des Endmodells gleich der des Golden Runs
            "klasse": ergebnisklasse(f_loss, f_acc, info["model_hash"], golden)}  # Abbruch, Maskiert, Toleriert oder Degradiert

# Auswertung einer Kampagne: sammeltabelle.csv und zusammenfassung.csv im Kampagnenordner
def evaluate_campaign(kampagnen_ordner, golden):
    kampagne = json.loads((kampagnen_ordner / "kampagne.json").read_text())  # Einstellungen der Kampagne + Namen aller gezogenen Fehler
    zeilen, fehlend = [], []  # ausgewertete Läufe / noch nicht fertige Läufe
    for name in kampagne["fehler"]:  # nur FehlerLäufe, die laut kampagne.json dazugehören
        lauf_ordner = kampagnen_ordner / name
        if not (lauf_ordner / f"{name}_lauf.json").exists():  # lauf.json wird erst nach dem Training geschrieben -> fehlt = Lauf nicht fertig
            fehlend.append(name)
            continue
        zeilen.append(evaluate_run(lauf_ordner, golden))  # eine Zeile der Sammeltabelle je fertigem Lauf

    # Sammeltabelle: eine Zeile je Fehlerlauf (Spalten = Vereinigung aller Felder, fehlende bleiben leer)
    spalten = []
    for z in zeilen:
        spalten += [k for k in z if k not in spalten]  # neue Spaltennamen anhängen, Reihenfolge bleibt erhalten
    # Spalten werden gesammelt da je nach Fehler unterschiedliche Felder (z.B. dim1, dim2, sample_in_batch)
    with open(kampagnen_ordner / "sammeltabelle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=spalten, restval="")  # restval="": fehlt ein Feld in einer Zeile, bleibt die Zelle leer
        w.writeheader()  # Kopfzeile mit Spaltennamen
        w.writerows(zeilen)  # alle Läufe

    # Zusammenfassung: Anteil je Klasse mit Wilson-Intervall
    n = len(zeilen)  # Anzahl ausgewerteter Läufe
    zusammenfassung = []
    for klasse in KLASSEN:  # feste Reihenfolge: Maskiert, Toleriert, Degradiert, Abbruch
        k = sum(z["klasse"] == klasse for z in zeilen)  # Anzahl Läufe in dieser Klasse (True zählt als 1)
        unten, oben = wilson(k, n)  # 95-%-Konfidenzintervall für den Anteil k/n
        zusammenfassung.append({"klasse": klasse, "n": n, "anzahl": k, "anteil": k / n if n else float("nan"),  # n = 0 (noch kein Lauf fertig) -> NaN statt Division durch 0
                                "ki_unten": unten, "ki_oben": oben})
    with open(kampagnen_ordner / "zusammenfassung.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zusammenfassung[0]))  # Spaltennamen aus der ersten Zeile, alle Zeilen haben dieselben
        w.writeheader()
        w.writerows(zusammenfassung)

    # Kurzmeldung je Kampagne, nicht fertige Läufe werden mitgezählt
    print(f"{kampagnen_ordner.name}: {n} von {kampagne['anzahl']} Läufen ausgewertet"
          + (f", {len(fehlend)} fehlen noch" if fehlend else ""))
    return kampagne, zusammenfassung, zeilen

def auswerten(pfad):
    # Einstieg: pfad ist ein Kampagnenordner, eine Trainingskonfiguration oder der Ordner ergebnisse
    pfad = Path(pfad)  # Text aus der Kommandozeile -> Pfadobjekt
    if (pfad / "kampagne.json").exists():  # Pfad ist ein einzelner Kampagnenordner
        golden = read_golden(pfad.parent)
        evaluate_campaign(pfad, golden)  # nur sammeltabelle.csv und zusammenfassung.csv dieser Kampagne
        return  # keine uebersicht.csv / alle_laeufe.csv

    if not (pfad / "golden" / "golden_lauf.json").exists():  # kein Golden Run im Ordner -> Pfad ist der Ordner ergebnisse
        # jede Trainingskonfiguration (Unterordner mit Golden Run) einzeln auswerten, wie beim direkten Aufruf mit ihrem Pfad
        for config_ordner in sorted(p for p in pfad.iterdir() if (p / "golden" / "golden_lauf.json").exists()):
            print(f"\n=== {config_ordner.name} ===")
            auswerten(config_ordner)
        return

    # Pfad ist eine Trainingskonfiguration: alle Kampagnen darunter + Übersicht über alle Kampagnen
    golden = read_golden(pfad)  # einmal lesen, gilt für alle Kampagnen
    uebersicht = []  # je Kampagne x Klasse eine Zeile
    alle_laeufe = []  # alle Läufe aller Kampagnen, eine Zeile je Lauf (für Tableau)

    # alle Unterordner mit kampagne.json, alphabetisch (golden/ und Dateien werden so übergangen)
    for kampagnen_ordner in sorted(p for p in pfad.iterdir() if (p / "kampagne.json").exists()):
        kampagne, zusammenfassung, zeilen = evaluate_campaign(kampagnen_ordner, golden)
        for z in zeilen:
            alle_laeufe.append({"modell": golden["modell"], "kampagne": kampagnen_ordner.name, **z})  # Modell und Kampagnenname vorne dran, dann alle Felder des Laufs
        einstellungen = {k: v for k, v in kampagne.items() if k not in ("fehler", "anzahl")}   # Einstellungen der Ziehung ohne Fehlerliste
        einstellungen["geplant"] = kampagne["anzahl"]                        # umbenannt, sonst Namenskonflikt mit "anzahl" je Klasse
        for zeile in zusammenfassung:  # je Klasse eine Zeile: Kampagne + Einstellungen + Anzahl/Anteil/KonvInt
            uebersicht.append({"modell": golden["modell"], "kampagne": kampagnen_ordner.name, **einstellungen, **zeile})

    # uebersicht.csv: alle Zeilen haben dieselben Spalten -> Spaltennamen aus der ersten Zeile
    if uebersicht:  # nur schreiben, wenn es überhaupt Kampagnen gibt
        with open(pfad / "uebersicht.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(uebersicht[0]))
            w.writeheader()
            w.writerows(uebersicht)

    # alle_laeufe.csv: Spalten je nach Fehlerort verschieden -> wie bei der Sammeltabelle alle Spaltennamen sammeln
    if alle_laeufe:
        spalten = []
        for z in alle_laeufe:
            spalten += [k for k in z if k not in spalten]           # Vereinigung aller Spalten (k, dim1, dim2, dim3, sample_in_batch je nach Ort)
        with open(pfad / "alle_laeufe.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=spalten, restval="")  # restval fehlende Felder bleiben leer
            w.writeheader()
            w.writerows(alle_laeufe)

    print(f"Toleranz {golden['toleranz']} Prozentpunkte ({FAKTOR_TOLERANZ} × Standardabweichung aus golden_streuung.json)")


if __name__ == "__main__":
    auswerten(sys.argv[1] if len(sys.argv) > 1 else "ergebnisse")   # ohne Argument: ganzer Ordner ergebnisse (relativ zum aktuellen Ordner, wie in main.py)
