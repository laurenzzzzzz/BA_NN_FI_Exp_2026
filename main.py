# Experimentalsystem: Fehlerinjektion (FP32-Bitfehler) in das Training neuronaler Netze mit PyTorch und PyTorchFI
# Start im Ordner des Repos: source .venv/bin/activate, dann python main.py
import csv, hashlib, json, math, struct, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # nur Dateien erzeugen, keine GUI
import matplotlib.pyplot as plt
import numpy as np      # SeedSequence: mehrere Seeds aus einem Seed ableiten
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorchfi.core import fault_injection
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

torch.set_num_threads(1)   # 1 Thread je Prozess


# ===== Modelle =====

# Eine FC-Schicht (nn.Linear) ist die Gewichtsmatrix zwischen zwei Neuronenschichten
class MLP78430010010(nn.Module):
    # MLP mit zwei verborgenen Schichten: 784-300-100-10; Aktivierungsfunktionen ReLU und log_softmax
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 300)  # Jede Linear-Schicht hat Gewichte und Biases, die trainiert werden.
        # fc1: Fully Connected Layer 1
        # 28x28 = 784 Pixel je Bild = Eingabeschicht 784 Neuronen, 1 Neuron je Pixel
        # * 300 Neuronen (Hidden Layer 1)= 235200 Gewichte;
        # jedes Neuron im Hidden Layer 1 hat jeweils 784 Gewichte (1 pro Pixel) + 1 Bias (Wie schnell feuert Neuron) = 785 Parameter je Neuron
        self.fc2 = nn.Linear(300, 100)
        # fc2: Fully Connected Layer 2
        # 300 Neuronen (Hidden Layer 1) * 100 Neuronen (Hidden Layer 2) = 30000 Gewichte;
        # jedes Neuron im Hidden Layer 2 hat jeweils 300 Gewichte (1 pro Neuron im Hidden Layer 1) + 1 Bias = 301 Parameter je Neuron
        self.fc3 = nn.Linear(100, 10)
        # Ausgabeschicht mit 10 Neuronen für die 10 MNIST Klassen (Ziffern 0-9)

    def forward(self, x):
        x = torch.flatten(x, 1)  # vorher: [64, 1, 28, 28] 64 Bilder, 1 Kanal, 28 Zeilen, 28 Spalten, nachher: [64, 784] 64 Bilder, je eine lange Reihe aus 784 Zahlen
        x = self.fc1(x)  # Neuronen im Hidden Layer 1 berechnen ihre Werte, Input: 784 Zahlen, Output: 300 Zahlen
        x = F.relu(x)  # Aktivierungsfunktion ReLU (Rectified Linear Unit) auf die 300 Zahlen anwenden, negative Werte werden zu 0
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        output = F.log_softmax(x, dim=1)  # Aktivierungsfunktion Softmax auf die 10 Zahlen anwenden, dim=1 bedeutet, dass die Softmax-Funktion auf die Spalten angewendet wird (also auf die 10 Zahlen je Bild)
        # Bei softmax Normalisiert output zwischen 0 u. 1 also auf wahrscheinlichkeiten , sodass die Summe der Ausgabeschicht 1 ist, log_softmax das dann logarithmiert
        # bei log_softmax Werte <= 0, je näher an 0, desto wahrscheinlicher;
        return output

class MLP78430010(nn.Module):
    # MLP mit einer verborgenen Schicht: 784-300-10
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 300)   # 235200 Gewichte
        self.fc2 = nn.Linear(300, 10)    # Ausgabeschicht, 3000 Gewichte

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

class CNNLeNet5(nn.Module):
    # CNN LeNet-5 für MNIST: zwei Conv-Schichten mit Pooling, danach drei FC-Schichten 400-120-84-10
    # Heute übliche Form: ReLU statt tanh, Max- statt Average-Pooling, log_softmax am Ausgang (wie bei den MLPs)
    # Pooling ist je Conv-Schicht ein eigenes Modul: an seinem Eingang sitzt der Hook für Post-Aktivierungsfehler
    def __init__(self):
        super().__init__()
        # Conv2d(in_channels, out_channels, kernel_size)
        # in_channels	Tiefe jedes Kernels, also Anzahl Ebenen
        # out_channels	Anzahl der Kernel = Anzahl erzeugter Feature Maps
        # kernel_size	Höhe und Breite jeder Ebene
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 1 Kanal (Graustufen);  6 Faltungskernel je 5x5 = 150 Gewichte + 6 Bias (Jeder Faltungskernel hat einen Bias)
        # padding 2: Rand aus Nullen, damit aus dem 28x28-Bild Eingabe 28x28 Feature-Maps Ausgabe entsteht (das Original LeNet 5 rechnet mit 32x32-Bildern)
        self.pool1 = nn.MaxPool2d(2)                             # Teilt Feature-Maps in 2x2-Felder (behält aus jedem Feld den größten Wert): 28x28 -> 14x14
                                                                 # conv2 bekommt die 6 Feature-Maps je Bild mit 14x14 Pixel je Bild als Eingang
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)             # 6 Feature-Maps 14x14 -> 16 Feature-Maps 10x10; 16 Faltungskernel mit je 6 Ebenen 5x5  (Jede Ebene faltet dabei eine Ebene der Eingangs Feauture-Maps, diese Zwischenergebnisse werden addiert)
                                                                 # = 16 * 6 * 5 * 5 = 2400 Gewichte + 16 Bias
        self.pool2 = nn.MaxPool2d(2)                             # 10x10 -> 5x5
                                                                 # Nachgeschaltetes MLP
        self.fc1 = nn.Linear(16 * 5 * 5, 120)                    # 16 Feature-Maps je 5x5 = 400 Eingänge; 48000 Gewichte
        self.fc2 = nn.Linear(120, 84)                            # 10080 Gewichte
        self.fc3 = nn.Linear(84, 10)                             # Ausgabeschicht, 840 Gewichte

    def forward(self, x):         # Kommentare Bei Annahme Batchsize = 64
        x = self.conv1(x)         # Eingabe: [64, 1, 28, 28] -> Ausgabe: [64, 6, 28, 28]: 64 Bilder, je Bild 6 Feature-Maps mit 28 Zeilen, 28 Spalten
        x = F.relu(x)             # Aktivierungsfunktion ReLU auf die 6 Feature-Maps je Bild anwenden
        x = self.pool1(x)         # -> [64, 6, 14, 14]
        x = self.conv2(x)         # -> [64, 16, 10, 10]
        x = F.relu(x)
        x = self.pool2(x)         # -> [64, 16, 5, 5]
        x = torch.flatten(x, 1)   # -> [64, 400]: je Bild eine lange Reihe aus 400 Zahlen
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        output = F.log_softmax(x, dim=1)
        return output


# Modelle über Namen auswählbar
MODELS = {
    "mlp-784-300-10": MLP78430010,
    "mlp-784-300-100-10": MLP78430010010,
    "cnn-lenet5": CNNLeNet5,
}

# Schichttypen, in die injiziert werden kann: Conv- und FC-Schichten (beide haben Gewichte und Bias)
LAYER_TYPES = (nn.Conv2d, nn.Linear)

# Gibt die Conv- und FC-Schichten eines Modells zurück
def fi_layers(model):
    # gleiche Reihenfolge und Nummerierung wie bei PyTorchFI; diese Nummer steht im Fehler als layer
    return [m for m in model.modules() if isinstance(m, LAYER_TYPES)]

# Form von Eingang und Ausgang jeder Schicht ohne Batch, z.B. conv1 in LeNet-5: (1, 28, 28) und (6, 28, 28)
def layer_shapes(model):
    # Ermittelt durch einen Probedurchlauf mit einem Nullbild (verbraucht keine Zufallszahlen, ändert das Modell nicht)
    formen = {}
    def merken(layer, inputs, output):
        formen[layer] = (tuple(inputs[0].shape[1:]), tuple(output.shape[1:]))   # [1:] lässt die Batch-Dimension weg
    handles = [layer.register_forward_hook(merken) for layer in fi_layers(model)]
    with torch.no_grad():
        model(torch.zeros(1, *train_set[0][0].shape))   # ein Bild aus Nullen in der Form eines Trainingsbilds
    for handle in handles:
        handle.remove()
    return [formen[layer] for layer in fi_layers(model)]

# Modul, das im Forward-Pass direkt auf eine Schicht und ihre Aktivierungsfunktion folgt (nächste Schicht oder Pooling)
def next_module(model, layer):
    # Voraussetzung: die Module sind im Modell in der Reihenfolge des Forward-Pass angelegt
    module = [m for m in model.modules() if not list(m.children())]   # nur Module ohne Untermodule, also nicht das Modell selbst
    return module[module.index(layer) + 1]

# Index des getroffenen Elements als Tupel aus den genannten Feldern des Fehlers
def ort_index(fault, *felder):
    # dim2 und dim3 sind nur bei Conv-Schichten gesetzt, bei FC-Schichten None und entfallen
    return tuple(getattr(fault, f) for f in felder if getattr(fault, f) is not None)

# Fortlaufender Trainingsschritt über alle Epochen gezählt
def fortlaufender_schritt(epoch, iteration, iters_per_epoch):
    # Fortlaufender Trainingsschritt (über alle Epochen gezählt) aus Epoche und Iteration innerhalb der Epoche
    return (epoch - 1) * iters_per_epoch + iteration


# ===== Fehler: eine Dataclass je Fehlerort =====
# Einheitliche Bedeutung der Indizes über alle Fehlerorte:
#   k      Ausgangsseite der Schicht: Empfänger-Neuron (FC) bzw. Faltungskernel = erzeugte Feature-Map (Conv)
#   dim1   Eingangsseite der Schicht: Sender-Neuron (FC) bzw. Ebene des Faltungskernels = eingehende Feature-Map (Conv)
#   dim2   nur Conv: Zeile (im Faltungskernel bzw. in der Feature-Map)
#   dim3   nur Conv: Spalte (im Faltungskernel bzw. in der Feature-Map)

# Basisklasse: Fehlermodell und Wahrscheinlichkeit, gilt für alle Fehlerorte
@dataclass(kw_only=True)
class FaultBase:
    mode: str = "flip"          # "flip", "stuck0" oder "stuck1"; ohne Angabe "flip"
    prob: float = 1.0           # nur bei Stuck-at: Wahrscheinlichkeit je Iteration nach dem Startschritt; 1.0 = permanent, < 1 = intermittierend

@dataclass
class WeightFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int       # Schicht-Nummer, zählt Conv- und FC-Schichten (MLP: 0 = fc1, 1 = fc2, 2 = fc3; CNN: 0 = conv1, 1 = conv2, 2 = fc1, 3 = fc2, 4 = fc3)
    k: int           # welches Empfänger-Neuron (Ausgang dieser FC-Schicht, Zeile der Gewichtsmatrix); Conv-Schicht: Nummer des Faltungskernels (Ausgangskanal)
    dim1: int        # welches Sender-Neuron aus der Schicht davor (Eingang dieser FC-Schicht, Spalte der Gewichtsmatrix); Conv-Schicht: Ebene des Faltungskernels (Eingangskanal)
    bit_pos: int     # welches Bit verfälscht (31 = Vorzeichen, 30–23 = Exponent, 22–0 = Mantisse)
    dim2: int | None = None   # nur Conv-Schicht: Zeile auf gewählter Ebene des Faltungskernel
    dim3: int | None = None   # nur Conv-Schicht: Spalte auf gewählter Ebene des Faltungskernel
    # Gewichtsmatrix hat Form [Neuronen, Eingänge], also [k, dim1]; Conv-Schicht: [Ausgangskanäle, Eingangskanäle, Zeilen, Spalten], also [k, dim1, dim2, dim3]

@dataclass
class BiasFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int    # Schicht
    k: int           # welches Neuron (Ausgang der FC-Schicht), dessen Bias verfälscht; Conv-Schicht: Nummer des Faltungskernels, jeder Kernel hat einen Bias (wirkt auf die ganze erzeugte Feature-Map)
    bit_pos: int     # welches Bit verfälscht

@dataclass
class PreActivationFault(FaultBase):
    # verfälscht die Ausgabe eines Wertes für eine Sample eines Neurons einer Linear-Schicht VOR Aktivierung (Prä-Aktivierung)
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int          # Schicht, deren Ausgabe verfälscht wird (Nummer wie bei WeightFault)
    sample_in_batch: int   # Position des Beispiels (Bei MNIST Bild) im aktuellen Batch bei batch_size= 64: (0–63, im letzten Batch einer Epoche nur 0–31)
    k: int                 # welches Neuron (Ausgang der FC-Schicht); Conv-Schicht: Nummer der erzeugten Feature-Map
    bit_pos: int           # welches Bit verfälscht
    dim2: int | None = None   # nur Conv-Schicht: Zeile in der Feature-Map
    dim3: int | None = None   # nur Conv-Schicht: Spalte in der Feature-Map

@dataclass
class PostActivationFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int          # Schicht, nach deren Aktivierung h verfälscht wird (auf Grafik h nach Aktivierung); nicht die letzte, da der Hook am Eingang des folgenden Moduls sitzt
    sample_in_batch: int   # Position des Beispiels (Bei MNIST Bild) im aktuellen Batch
    k: int                 # welches Neuron (Ausgang der FC-Schicht), dessen h verfälscht wird; Conv-Schicht: Nummer der erzeugten Feature-Map
    bit_pos: int           # welches Bit verfälscht
    dim2: int | None = None   # nur Conv-Schicht: Zeile in der Feature-Map
    dim3: int | None = None   # nur Conv-Schicht: Spalte in der Feature-Map

# Gradientenfehler entstehen erst nach der Loss-Berechnung, sichtbar werden sie also erst im Loss der nächsten Iteration
@dataclass
class WeightGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int    # Schicht
    k: int           # Empfänger-Neuron (nach Ausgang dieser FC-Schicht) (Zeile der Gewichtsmatrix); Conv-Schicht: Nummer des Faltungskernels (Ausgangskanal)
    dim1: int        # Sender-Neuron (vor Eingang in FC-Schicht) (Spalte der Gewichtsmatrix); Conv-Schicht: Ebene des Faltungskernels (Eingangskanal)
    bit_pos: int     # welches Bit verfälscht
    dim2: int | None = None   # nur Conv-Schicht: Zeile im Faltungskernel
    dim3: int | None = None   # nur Conv-Schicht: Spalte im Faltungskernel

@dataclass
class BiasGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int    # Schicht
    k: int           # Neuron am Ausgang der FC-Schicht = Index in bias.grad (out_features); Conv-Schicht: Nummer des Faltungskernels (jeder Kernel hat einen Bias)
    bit_pos: int     # welches Bit verfälscht

@dataclass
class DataGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritts
    layer: int          # Schicht, in die das h hineingeht dessen Gradient verfälscht wird (also die nächste Schicht, die h als Eingang hat); ab 1, da die erste Schicht die Bilder als Eingang hat
    sample_in_batch: int   # Position des Bilds im Batch
    dim1: int              # Neuron am Eingang der Schicht, dessen Gradient ∂L/∂h verfälscht wird; Conv-Schicht: Nummer der eingehenden Feature-Map (Eingangskanal)
    bit_pos: int           # welches Bit verfälscht
    dim2: int | None = None   # nur Conv-Schicht: Zeile in der eingehenden Feature-Map
    dim3: int | None = None   # nur Conv-Schicht: Spalte in der eingehenden Feature-Map

def fault_name(fault):
    # Dateiname für die Ergebnisse
    if fault is None:
        return "golden"
    zusatz = f"_{fault.mode}" if fault.prob == 1.0 else f"_{fault.mode}_{fault.prob}"
    conv = "" if getattr(fault, "dim2", None) is None else f"_y{fault.dim2}_x{fault.dim3}"   # nur bei Conv-Schichten: Zeile und Spalte
    if isinstance(fault, WeightFault):
        return f"weight_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_k{fault.k}_d{fault.dim1}{conv}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, BiasFault):
        return f"bias_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_k{fault.k}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, PreActivationFault):
        return f"preact_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_s{fault.sample_in_batch}_k{fault.k}{conv}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, PostActivationFault):
        return f"postact_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_s{fault.sample_in_batch}_k{fault.k}{conv}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, WeightGradFault):
        return f"wgrad_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_k{fault.k}_d{fault.dim1}{conv}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, BiasGradFault):
        return f"bgrad_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_k{fault.k}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, DataGradFault):
        return f"dgrad_e{fault.epoch}_i{fault.iteration}_L{fault.layer}_s{fault.sample_in_batch}_d{fault.dim1}{conv}_b{fault.bit_pos}{zusatz}"

# Liefert Gültige Wertebereiche je Fehlerort
def ortsbereiche(fault_class, model):
    # Erlaubte Schichten einer Fault-Klasse und je Schicht die obere Grenze (exklusiv) jedes Index
    layers, formen = fi_layers(model), layer_shapes(model)
    n = len(layers)
    if fault_class is PostActivationFault:
        schichten = range(0, n - 1)    # nicht die letzte: Hook sitzt am Eingang des folgenden Moduls
    elif fault_class is DataGradFault:
        schichten = range(1, n)        # ab 1: der Eingang der ersten Schicht sind die Bilder, dafür gibt es keinen Gradienten
    else:
        schichten = range(0, n)
    grenzen = {}
    for s in schichten:
        eingang, ausgang = formen[s]   # Form der Daten am Eingang und am Ausgang der Schicht
        if fault_class in (WeightFault, WeightGradFault):
            namen, form = ("k", "dim1", "dim2", "dim3"), layers[s].weight.shape   # FC: [Ausgänge, Eingänge]; Conv: [Faltungskernel, Ebene, Zeilen, Spalten]
        elif fault_class is DataGradFault:
            namen, form = ("dim1", "dim2", "dim3"), eingang                       # Gradient am Eingang der Schicht; FC: [Eingänge]; Conv: [eingehende Feature-Maps, Zeilen, Spalten]
        elif fault_class in (BiasFault, BiasGradFault):
            namen, form = ("k",), layers[s].bias.shape                            # ein Bias je Neuron (FC) bzw. je Faltungskernel (Conv)
        else:                                                                     # Prä- und Post-Aktivierung
            namen, form = ("k", "dim2", "dim3"), ausgang                          # Wert am Ausgang der Schicht; FC: [Neuronen]; Conv: [Erzeugte Feature-Maps, Zeilen, Spalten]
        grenzen[s] = dict(zip(namen, form))   # zip hört bei der kürzeren Folge auf: FC-Schichten erhalten kein dim2/dim3
    return grenzen


# ===== Fehlermodell =====

# Wendet das Fehlermodell auf Bit bit des FP32-Werts x an und gibt die verfälschte Kopie zurück
def apply_fault(x, bit, mode):

    y = x.detach().clone()       # Lösen Wert aus Gradientenberechnung, Kopie erstellen, damit x unverändert bleibt
    bits = y.view(torch.int32)   # Wert y als Ganzzahl interpretieren, da Bitoperationen auf Ganzzahlen durchgeführt werden müssen in pytorch
    if mode == "flip":
        bits ^= 1 << bit         # Bit kippen mittels XOR; ändert auch y, da bits und y denselben Speicher teilen
    elif mode == "stuck1":
        bits |= 1 << bit         # Bit auf 1 setzen
    elif mode == "stuck0":
        bits &= ~(1 << bit)      # Bit auf 0 setzen
    return y


# ===== Injektionsfunktionen je Fehlerort =====

# Ort E: Gewicht über PyTorchFI verfälschen (PyTorchFI arbeitet auf einer Modellkopie, deren Zustand danach übernommen wird)
def inject_weight_fault(model, pfi, fault):
    layers = fi_layers(model)
    w = layers[fault.layer].weight
    idx = ort_index(fault, "k", "dim1", "dim2", "dim3")   # FC: [k, dim1]; Conv: [k, dim1, dim2, dim3]
    before = w[idx].item()

    corrupt = pfi.declare_weight_fi(
        layer_num=[fault.layer], k=[fault.k], dim1=[fault.dim1], dim2=[fault.dim2], dim3=[fault.dim3],   # dim2/dim3 bei FC-Schichten None
        function=lambda weight, idx: apply_fault(weight[idx], fault.bit_pos, fault.mode), # Lamba ist wie def Funktion Eingabe: (weigt, idx) -> Rückgabe: apply_fault(weight[idx], fault.bit_pos, fault.mode)
    )
    model.load_state_dict(corrupt.state_dict())

    print(f"Injektion: Schicht {fault.layer}, Gewicht {list(idx)}, Bit {fault.bit_pos}: "
          f"{before:.6f} -> {w[idx].item():.6e}")

    log_injection("Gewicht", ",".join(map(str, idx)), fault, before, w[idx].item())

# Ort F: Bias direkt im Trainingsmodell verfälschen (reines PyTorch, PyTorchFI kann nur Gewichte)
def inject_bias_fault(model, fault):
    layers = fi_layers(model)
    b = layers[fault.layer].bias   # Bias-Vektor der Schicht
    before = b[fault.k].item()

    with torch.no_grad():   # Parameter direkt ändern ohne PyTorch als Rechenschritt mitschreibt
        b[fault.k] = apply_fault(b[fault.k], fault.bit_pos, fault.mode)

    print(f"Injektion Bias: Schicht {fault.layer}, Neuron {fault.k}, Bit {fault.bit_pos}: "
          f"{before:.6f} -> {b[fault.k].item():.6e}")
    log_injection("Bias", f"{fault.k}", fault, before, b[fault.k].item())

# Ort A: Forward- und Backward-Pass mit Fehler in Wert vor Aktivierung, ersetzt normalen Forward/Backward
def inject_pre_activation_fault(model, pfi, fault, images, labels):
    # Verfälscht wird ein einzelner Wert: die Ausgabe eines Neurons einer Schicht für ein Sample im Batch,
    # zwischen der Berechnung der Schicht (gewichtete Summe + Bias) und der Aktivierungsfunktion
    idx = ort_index(fault, "sample_in_batch", "k", "dim2", "dim3")   # FC: [Sample, Neuron]; Conv: [Sample, Feature-Map, Zeile, Spalte]

    def hook(_module, _inputs, output):
        # von PyTorchFI an jede Conv- und FC-Schicht der Kopie gehängt, von PyTorch im Forward-Pass nach jeder dieser Schichten aufgerufen
        if pfi.get_current_layer() == fault.layer:     # nur in der gewünschten Schicht
            before = output[idx]  # Lesen Wert Neuron für Sample im Batch vor Aktivierung
            after = apply_fault(before, fault.bit_pos, fault.mode)  # Anwenden des Fehlers auf diesen Wert

            corrupted = output.detach().clone()  # Kopie der Ausgabe der gesamten Schicht
            corrupted[idx] = after   # gekippten Wert eintragen
            print(f"Injektion Prä-Aktivierung: Schicht {fault.layer}, [Sample, Neuron] {list(idx)}, "
                  f"Bit {fault.bit_pos}: {before.item():.6f} -> {after.item():.6e}")
            log_injection("Prä-Aktivierung", ",".join(map(str, idx)), fault, before.item(), after.item())
            pfi.updateLayer()
            return output - output.detach() + corrupted  # Ausgabe der Schicht im Forward-Pass wird durch die Kopie ersetzt, die den Fehler enthält
        pfi.updateLayer()  # Schichtzähler weiter, auch wenn nichts verfälscht wurde

    # Modellkopie corrupt mit aktuellem Trainingsstand + Hook an jeder Conv- und FC-Schicht;
    # Achtung: PyTorchFI nennt den Index des Neurons bzw. der Feature-Map dim1, hier ist das k
    corrupt = pfi.declare_neuron_fi(batch=[fault.sample_in_batch], layer_num=[fault.layer], dim1=[fault.k],
                                    dim2=[fault.dim2], dim3=[fault.dim3], function=hook)
    output = corrupt(images)            # Forward durch die Kopie; der Hook greift nach jeder Schicht vor der Aktivierungsfunktion
    loss = F.nll_loss(output, labels)   # Loss berechnet mit dem verfälschten Wert
    loss.backward()                     # Backward durch die Kopie

    # Gradienten der Kopie (berechnet mit dem verfälschten Wert) ins Trainingsmodell übertragen, damit optimizer.step() sie verwendet
    for p, pc in zip(model.parameters(), corrupt.parameters()):
        p.grad = pc.grad

    return loss

# Ort B: Forward- und Backward-Pass mit Fehler in der Post-Aktivierung (Hook am Eingang des folgenden Moduls)
def inject_post_activation_fault(model, fault, images, labels):
    layers = fi_layers(model)
    idx = ort_index(fault, "sample_in_batch", "k", "dim2", "dim3")   # FC: [Sample, Neuron]; Conv: [Sample, Feature-Map, Zeile, Spalte]

    def hook(_module, inputs):
        # inputs[0] = h = Aktivierungsfunktion(Ausgabe von layers[fault.layer]), Form [Batch, out_features]; Conv-Schicht: [Batch, Feature-Maps, Zeilen, Spalten]
        h = inputs[0]
        corrupted = h.detach().clone()
        before = corrupted[idx].item()
        corrupted[idx] = apply_fault(corrupted[idx], fault.bit_pos, fault.mode)
        log_injection("Post-Aktivierung", ",".join(map(str, idx)), fault, before, corrupted[idx].item())
        print(f"Injektion Post-Aktivierung: Schicht {fault.layer}, [Sample, Neuron] {list(idx)}, Bit {fault.bit_pos}: {before:.6e} -> {corrupted[idx].item():.6e}")
        return (h - h.detach() + corrupted,)   # Wert = verfälscht, Gradient fließt unverändert zu h zurück

    # h existiert erst als Eingang des folgenden Moduls, deshalb sitzt der Hook dort: nächste FC-Schicht, bei Conv-Schichten das Pooling
    handle = next_module(model, layers[fault.layer]).register_forward_pre_hook(hook)
    output = model(images)
    loss = F.nll_loss(output, labels)
    loss.backward()
    handle.remove()
    return loss

# Ort C: Gewichtsgradient nach backward() direkt in weight.grad verfälschen
def inject_weight_grad_fault(model, fault):
    layers = fi_layers(model)
    grad = layers[fault.layer].weight.grad   # Gewichtsgradient dL/dW, von backward() gerade berechnet
    idx = ort_index(fault, "k", "dim1", "dim2", "dim3")   # FC: [k, dim1]; Conv: [k, dim1, dim2, dim3]
    before = grad[idx].item()
    grad[idx] = apply_fault(grad[idx], fault.bit_pos, fault.mode)
    print(f"Injektion Gewichtsgradient: Schicht {fault.layer}, Gradient {list(idx)}, Bit {fault.bit_pos}: {before:.6e} -> {grad[idx].item():.6e}")
    log_injection("Gewichtsgradient", ",".join(map(str, idx)), fault, before, grad[idx].item())

# Ort G: Bias-Gradient nach backward() direkt in bias.grad verfälschen
def inject_bias_grad_fault(model, fault):
    layers = fi_layers(model)
    grad = layers[fault.layer].bias.grad   # Bias-Gradient dL/db, von backward() gerade berechnet
    before = grad[fault.k].item()
    grad[fault.k] = apply_fault(grad[fault.k], fault.bit_pos, fault.mode)
    print(f"Injektion Bias-Gradient: Schicht {fault.layer}, Neuron {fault.k}, Bit {fault.bit_pos}: {before:.6e} -> {grad[fault.k].item():.6e}")
    log_injection("Bias-Gradient", f"{fault.k}", fault, before, grad[fault.k].item())

# Ort D: Forward- und Backward-Pass mit Fehler im Data-Gradient (Backward-Hook an der Schicht)
def inject_data_grad_fault(model, fault, images, labels):
    layers = fi_layers(model)
    idx = ort_index(fault, "sample_in_batch", "dim1", "dim2", "dim3")   # FC: [Sample, Eingang]; Conv: [Sample, Eingangskanal, Zeile, Spalte]

    def hook(_module, grad_input, _grad_output):
        # grad_input[0] = dL/dh, Gradient der Daten, die in diese Schicht hineingehen, Form [Batch, in_features]; Conv-Schicht: [Batch, Kanäle, Zeilen, Spalten]
        g = grad_input[0].clone()
        before = g[idx].item()
        g[idx] = apply_fault(g[idx], fault.bit_pos, fault.mode)
        print(f"Injektion Data Gradient: Schicht {fault.layer}, [Sample, Eingang] {list(idx)}, Bit {fault.bit_pos}: {before:.6e} -> {g[idx].item():.6e}")
        log_injection("Data Gradient", ",".join(map(str, idx)), fault, before, g[idx].item())
        return (g,)   # g, Tupel mit einem Element: Tensor g #ersetzt grad_input, wird so an die vorherige Schicht weitergereicht
    handle = layers[fault.layer].register_full_backward_hook(hook)
    output = model(images)
    loss = F.nll_loss(output, labels)
    loss.backward()
    handle.remove()
    return loss


# ===== Injektionsprotokoll =====

# Protokoll der Injektionen des aktuellen Laufs (jeder Prozess hat seine eigene Liste)
INJECTION_LOG = []
CURRENT_STEP = {"epoch": 0, "iteration": 0}   # wird in train_one_epoch je Iteration gesetzt

# FP32-Bitmuster eines Werts (IEEE 754) als Text aus 32 Zeichen 0/1
def float_bits(v):
    # wandelt Fließkommazahl (v) in ihre exakte 32-Bit-Binärdarstellung (IEEE 754) um und gibt diese als Text-String
    return f"{struct.unpack('<I', struct.pack('<f', v))[0]:032b}"

# Eine Injektion mit Wert vorher und nachher ins Protokoll schreiben
def log_injection(ort, index, fault, before, after):
    INJECTION_LOG.append({
        "epoch": CURRENT_STEP["epoch"], "iteration": CURRENT_STEP["iteration"],
        "ort": ort, "index": index, "bit": fault.bit_pos, "mode": fault.mode,
        "vorher": repr(before), "nachher": repr(after),
        "vorher_bits": float_bits(before), "nachher_bits": float_bits(after),
    })

# Protokoll des Laufs als CSV speichern
def save_injection_log(path):
    fields = ["epoch", "iteration", "ort", "index", "bit", "mode", "vorher", "nachher", "vorher_bits", "nachher_bits"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(INJECTION_LOG)


# ===== Ergebnisdateien: Laufinfos und Kampagne als JSON, Verlauf als CSV, Diagramm =====
# (nutzt phase_range und train_set, die weiter unten definiert sind; erst beim Aufruf benötigt)

# Prüfsumme über den gesamten Modellzustand (Gewichte, Biases und ggf. weitere gespeicherte Werte):
def model_hash(model):
    # gleiche Prüfsumme = Endmodell bitgleich
    return hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()

# In welcher Phase des Lernratenplans ein fortlaufender Trainingsschritt liegt
def phase_von_schritt(step, total_steps, lr_schedule):
    if lr_schedule != "wsd":
        return "gesamt"
    for phase in ("warmup", "stable", "decay"):
        erster, letzter = phase_range(phase, total_steps, lr_schedule)
        if erster <= step <= letzter:
            return phase

# Name des Kampagnenordners aus allen Einstellungen der Ziehung, damit verschiedene Kampagnen nicht kollidieren
def kampagnen_name(kampagnen_seed, kampagne):
    return (f"kampagne_{kampagne['fault_class'].__name__}_{kampagne['mode']}_p{kampagne['prob']}_{kampagne['phase']}"
            f"_{kampagne['bit_group']}_bitrand{kampagne['bit_random']}_layer{kampagne['layer']}_kseed{kampagnen_seed}")

# Kampagne (Einstellungen der Ziehung + Namen aller gezogenen Fehler) als kampagne.json im Kampagnenordner ablegen
def save_campaign(kampagnen_ordner, kampagnen_seed, anzahl, kampagne, faults):
    info = {**kampagne, "fault_class": kampagne["fault_class"].__name__,
            "kampagnen_seed": kampagnen_seed, "anzahl": anzahl,
            "fehler": [fault_name(f) for f in faults]}
    with open(kampagnen_ordner / "kampagne.json", "w") as f:
        json.dump(info, f, indent=2)

# Einstellungen, Fehler und Prüfsumme des Endmodells eines Laufs als JSON
def save_run_info(path, model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, hash_endmodell):
    info = {"model_name": model_name, "seed": seed, "epochs": epochs, "lr_schedule": lr_schedule,
            "batch_size": batch_size, "learning_rate": learning_rate, "model_hash": hash_endmodell}
    if fault is not None:
        iters_per_epoch = math.ceil(len(train_set) / batch_size)
        startschritt = fortlaufender_schritt(fault.epoch, fault.iteration, iters_per_epoch)
        info["fehlerklasse"] = type(fault).__name__
        info["fehler"] = asdict(fault)                       # alle Felder des Fehlers, z. B. layer, k, dim1, bit_pos, mode, prob
        info["startschritt"] = startschritt
        info["phase"] = phase_von_schritt(startschritt, epochs * iters_per_epoch, lr_schedule)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)

# Verlauf eines Laufs (Loss je Iteration, Test-Accuracy je Epoche) als CSV speichern
def save_rows(rows, path):
    
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "iteration", "loss", "test_acc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Gespeichert: {path}")

# Liest eine Ergebnis-CSV: Loss je Iteration, Epoche je Iteration, Test-Accuracy je Epoche
def read_rows(path):
    losses, epochs, accs = [], [], {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            losses.append(float(r["loss"]))  # "nan" und "inf" werden korrekt zu float
            epochs.append(int(r["epoch"]))
            if r["test_acc"] != "":  # nur in der letzten Iteration jeder Epoche gefüllt
                accs[int(r["epoch"])] = float(r["test_acc"])
    return losses, epochs, accs

# Vergleicht Fehlerlauf mit Golden Run und speichert Diagramm als PNG
def plot_run(golden_path, fault_path, fault, out):
    g_loss, g_epochs, g_acc = read_rows(golden_path)
    f_loss, _, f_acc = read_rows(fault_path)

    # Fortlaufende x-Achse: Zeilennummer in der CSV (beide Dateien haben dieselbe Reihenfolge)
    x_golden = range(len(g_loss))
    x_fehler = range(len(f_loss))

    # Abweichung je Iteration; zip hört beim kürzeren Lauf auf (Fehlerlauf bei Abbruch)
    delta = [abs(f - g) for f, g in zip(f_loss, g_loss)]

    # Injektionszeitpunkt auf der fortlaufenden Achse
    iters_per_epoch = g_epochs.count(1)
    inj_x = fortlaufender_schritt(fault.epoch, fault.iteration, iters_per_epoch)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    # Oben: Loss beider Läufe
    ax1.plot(x_golden, g_loss, color="#2a78d6", linewidth=1, label="Golden Run")
    ax1.plot(x_fehler, f_loss, color="#eb6834", linewidth=1, label="Fehlerlauf")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax1.set_yscale("log")

    # Unten: Abweichung vom Golden Run (log-Skala nur, wenn es überhaupt eine Abweichung gibt)
    if any(d > 0 for d in delta):
        ax2.plot(range(len(delta)), delta, color="#eb6834", linewidth=1)
        ax2.set_yscale("log", nonpositive="mask")  # Werte <= 0 (Δ = 0 vor der Injektion) nicht zeichnen
    else:
        ax2.text(0.5, 0.5, "keine Abweichung im Loss", transform=ax2.transAxes,
                 ha="center", va="center", color="gray")
    ax2.set_ylabel("|Loss Fehler - Loss Golden|")
    ax2.set_xlabel("Iteration (fortlaufend über alle Epochen)")

    for ax in (ax1, ax2):
        ax.axvline(inj_x, color="gray", linestyle="--", linewidth=1)

    # Test-Accuracy der letzten Epoche; bei Abbruch gibt es im Fehlerlauf keine
    last_epoch = max(g_acc)
    acc_g = f"{g_acc[last_epoch]:.2%}"
    if last_epoch in f_acc:
        acc_f = f"{f_acc[last_epoch]:.2%}"
    else:
        acc_f = f"Abbruch bei Iteration {len(f_loss) - 1}"  # letzte Zeile ist die mit nan/inf
    ax1.set_title(f"{fault_name(fault)} | Acc Golden {acc_g} | Fehler {acc_f}")

    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)  # sonst bleiben in einer Schleife alle Figuren im Speicher
    print(f"Gespeichert: {out}")


# ===== Zeitverhalten: wann ein Fehler injiziert wird =====

# Entscheidet, ob in dieser Epoche und Iteration injiziert wird, abhängig vom Zeitverhalten (transient, permanent, intermittierend)
def fault_active(fault, epoch, batch_idx, iters_per_epoch, fi_gen):
    if fault is None:
        return False
    step = fortlaufender_schritt(epoch, batch_idx, iters_per_epoch)                # aktueller Trainingsschritt
    start = fortlaufender_schritt(fault.epoch, fault.iteration, iters_per_epoch)   # Startschritt des Fehlers
    if step < start:
        return False
    if step == start:
        return True   # im Startschritt wirkt der Fehler immer
    if fault.mode == "flip":
        return False  # Bitflip = transient: nur im Startschritt
    if fault.prob == 1.0:
        return True   # Stuck-at mit prob 1 = permanent
    return torch.rand(1, generator=fi_gen).item() < fault.prob   # Stuck-at mit prob < 1 = intermittierend


# ===== Lernratenplan WSD (Warmup, Stable, Decay) =====

# Phasengrenzen des WSD-Plans: 5 % Warmup, 10 % Decay, dazwischen Stable
def wsd_boundaries(total_steps, warmup=0.05, decay=0.10):
    warmup_steps = round(warmup * total_steps)
    decay_steps = round(decay * total_steps)
    decay_start = total_steps - decay_steps
    return warmup_steps, decay_steps, decay_start

# WSD = Warmup, Stable, Decay, Lernratenplan: linearer Anstieg in Warmup-Phase, dann konstante Lernrate, dann lineares Abfallen in Decay-Phase
def wsd_factor(step, total_steps):
    # Faktor für die Lernrate im Trainingsschritt step (0 ... total_steps-1), wird mit der maximalen Lernrate multipliziert:
    warmup_steps, decay_steps, decay_start = wsd_boundaries(total_steps)
    if step < warmup_steps: # Schritt ist in Warmup-Phase
        return (step + 1) / warmup_steps          # Warmup: linear von klein bis 1
    if step < decay_start:
        return 1.0                                # Stable: volle Lernrate
    return (total_steps - step) / decay_steps     # Decay: linear von 1 Richtung 0


# ===== Training und Test =====

# Eine Epoche trainieren (Verlustfunktion NLLLoss) mit den Eingriffspunkten der Fehlerinjektion
def train_one_epoch(model, train_loader, optimizer, epoch, pfi, fault=None, lr_scheduler=None, fi_gen=None):
    # Rückgabe: Loss je Iteration und ob das Training abgebrochen wurde
    model.train()   # Trainingsmodus aktivieren
    saved_losses = []
    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()               # alte Gradienten leeren
        CURRENT_STEP["epoch"], CURRENT_STEP["iteration"] = epoch, batch_idx   # für das Injektionsprotokoll

        fault_now = fault_active(fault, epoch, batch_idx, len(train_loader), fi_gen)   # True, wenn in diesem Trainingsschritt injiziert wird
        # "Defekte Stelle" im Batch: ist der Batch kleiner, liegt dort kein Bild -> in diesem Schritt kein Fehler
        if fault_now and hasattr(fault, "sample_in_batch") and fault.sample_in_batch >= images.shape[0]:
            fault_now = False

        # FI - Gewicht/Bias: vor dem Forward-Pass dieser Iteration (= nach step() der vorherigen)
        if fault_now and isinstance(fault, WeightFault):
            inject_weight_fault(model, pfi, fault)
        if fault_now and isinstance(fault, BiasFault):
            inject_bias_fault(model, fault)

        # FI - Prä-Aktivierung: Forward/Backward mit Fehler statt normalem Forward/Backward
        if fault_now and isinstance(fault, PreActivationFault):
            loss = inject_pre_activation_fault(model, pfi, fault, images, labels)

        # FI - Post-Aktivierung: im Forward-Pass, zwischen Aktivierung und nächster FC-Schicht
        elif fault_now and isinstance(fault, PostActivationFault):
            loss = inject_post_activation_fault(model, fault, images, labels)

        # FI - Data-Gradient: eigener Forward/Backward statt normalem; der Hook verfälscht dL/dh während backward()
        elif fault_now and isinstance(fault, DataGradFault):
            loss = inject_data_grad_fault(model, fault, images, labels)

        else:
            output = model(images)              # Forward: Batchsize, Ergebnisswerte; Liefert also für 64 Bilder (jedes Bild im Batch) jeweils 10 Ergebnisswerte[64, 10]
            loss = F.nll_loss(output, labels)   # Loss: wie falsch?; berechnen mit negative Log-Likelihood, labels sind die richtigen Ziffern, output die Vorhersagen des Modells
            loss.backward()                     # Backward: Gradienten für alle Parameter

        # FI - Gewichtsgradient: nach backward(), vor step()
        if fault_now and isinstance(fault, WeightGradFault):
            inject_weight_grad_fault(model, fault)

        # FI - Bias-Gradient: nach backward(), vor step()
        if fault_now and isinstance(fault, BiasGradFault):
            inject_bias_grad_fault(model, fault)

        lr_now = optimizer.param_groups[0]["lr"]   # Lernrate dieser Iteration (für die Ausgabe)
        optimizer.step()                           # Parameter aktualisieren

        # Defekte Speicherzelle: auch der vom Update geschriebene Wert kann das festgehaltene Bit nicht ändern, deshalb wird es nach dem Update erneut gesetzt
        if fault_now and fault.mode in ("stuck0", "stuck1") and isinstance(fault, WeightFault):
            inject_weight_fault(model, pfi, fault)
        if fault_now and fault.mode in ("stuck0", "stuck1") and isinstance(fault, BiasFault):
            inject_bias_fault(model, fault)

        if lr_scheduler is not None:
            lr_scheduler.step()   # Zähler des Lernratenplans erhöhen, Lernrate für den nächsten Trainingsschritt in den Optimizer eintragen

        saved_losses.append(loss.item())

        if batch_idx % 100 == 0:
            print(f"Epoche {epoch} | Iteration {batch_idx} | LR {lr_now:.6f}  | Loss {loss.item():.4f}")

        # Trainingsabbruch bei NaN oder Inf im Loss
        if not math.isfinite(loss.item()):
            print(f"Abbruch: Loss {loss.item()} in Epoche {epoch}, Iteration {batch_idx}")
            return saved_losses, True   # True = abgebrochen

    return saved_losses, False          # False = nicht abgebrochen

# Test-Accuracy des Modells auf den Testdaten (ohne Fehlerinjektion)
def test_one_epoch(model, test_loader):
    model.eval()   # Testmodus aktivieren
    correct_images = 0
    with torch.no_grad():   # keine Gradientenberechnung, es wird nur getestet
        for images, labels in test_loader:
            output = model(images)        # Form [Batchgröße, 10], also für jedes Bild 10 Ergebniswerte
            pred = output.argmax(dim=1)   # argmax gibt Index größten Wertes zurück, also vorhergesagte Ziffer, dim=1 Ergebnis je Zeile also Bild jede Spalte prüfen
            correct_images = correct_images + (pred == labels).sum().item()   # Vorhersage mit Label vergleichen

    saved_accuracy = correct_images / len(test_loader.dataset)
    print(f"Test-Accuracy: {saved_accuracy:.2%}")
    return saved_accuracy


# ===== Daten =====
# MNIST, einmal geladen (enthält keinen Zufall); Normalisierung wie im PyTorch-Beispiel:
# https://github.com/pytorch/examples/blob/main/mnist/main.py
transform = transforms.Compose([
    transforms.ToTensor(),   # Daten in Tensor umwandeln
    transforms.Normalize((0.1307,), (0.3081,)),
])
# MNIST ist schon in Trainings- und Testdaten aufgeteilt: 60.000 Trainingsbilder, 10.000 Testbilder
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST("./data", train=False, transform=transform)


# ===== Seeds =====
# Je Zweck ein eigener Seed, abgeleitet aus Basis-Seed + Zweck über SeedSequence,
# damit sich Zufallsfolgen weder innerhalb eines Laufs noch über Läufe hinweg überschneiden
# https://numpy.org/doc/stable/reference/random/parallel.html
ZWECK = {"init": 0, "daten": 1, "fi": 2, "fehlerliste": 3}   # neue Zwecke nur hinten anfügen, sonst ändern sich die Seeds

# Seed für einen Zweck aus dem Basis-Seed ableiten; zusatz: weitere Zahlen, die in den Seed eingehen sollen (z. B. die Fehler-ID)
def seed_fuer(seed, zweck, *zusatz):
    return int(np.random.SeedSequence([ZWECK[zweck], seed, *zusatz]).generate_state(1)[0])


# ===== Zufallsziehung der Fehler =====
# Festgelegt je Kampagne: Fehlerort (Fault-Klasse), Fehlermodell (mode, prob), Trainingsphase und Bitgruppe
# Zufällig gezogen je Fehler: Schicht (falls nicht vorgegeben), Element (k, dim1, ... je nach Ort), Startschritt in der Phase, Bit in der Gruppe

# Erster und letzter fortlaufender Trainingsschritt einer Phase des WSD-Lernratenplans
def phase_range(phase, total_steps, lr_schedule):
    if phase == "gesamt":
        return 0, total_steps - 1
    if lr_schedule != "wsd":
        raise ValueError(f"Phase {phase} gibt es nur beim Lernratenplan wsd")
    warmup_steps, _, decay_start = wsd_boundaries(total_steps)
    if phase == "warmup":
        return 0, warmup_steps - 1
    if phase == "stable":
        return warmup_steps, decay_start - 1
    if phase == "decay":
        return decay_start, total_steps - 1
    raise ValueError(f"Unbekannte Phase: {phase}")

BIT_GROUPS = {"vorzeichen": range(31, 32), "exponent": range(23, 31), "mantisse": range(0, 23)}
BIT_FIXED = {"vorzeichen": 31, "exponent": 30, "mantisse": 22}   # fester Vertreter je Gruppe (höchstwertiges Bit)

# Zufallszahl 0 ... anzahl-1 aus übergebenen Generator gleicherverteilt ziehen
def draw_index(gen, anzahl):
    # Gleichverteilte ganze Zahl 0 ... anzahl-1 aus dem übergebenen Generator
    return int(torch.randint(anzahl, (1,), generator=gen))

# Zieht einen gültigen zufälligen Fehler
def random_fault(fault_class, gen, model, *, mode, prob=1.0, phase, bit_group, bit_random,
                 epochs, batch_size, lr_schedule, layer=None):
    # Es wird immer in derselben Reihenfolge gleich oft gezogen (Ort, Schritt, Bit, Bild),
    # damit die Schalter layer und bit_random die übrigen Ziehungen nicht verschieben
    grenzen = ortsbereiche(fault_class, model)

    # Ort (Schicht + Element): gleichverteilt über alle Elemente der erlaubten Schichten,
    # große Schichten werden dadurch entsprechend ihrer Größe häufiger getroffen; bei vorgegebener Schicht nur in dieser
    if layer is not None and layer not in grenzen:
        raise ValueError(f"layer {layer} ist für {fault_class.__name__} nicht möglich, erlaubt: {list(grenzen)}")
    schichten = [layer] if layer is not None else list(grenzen)   # erlaubte Schichten der Fault-Klasse, bei vorgegebener Schicht nur diese
    groessen = {} # Speichert Anzahl Elemente (Abhängig vom Fehlerort) je Schicht als Dictionary z.B Gewichte: k * dim1{0: 235200, 1: 3000, 2: 10} für fc1, fc2, fc3
    for s in schichten:
        groessen[s] = math.prod(grenzen[s].values())  # Grenzen der Schicht multiplizieren, z. B. fc1: 300 * 784 = 235200 Gewichte; conv1 in LeNet-5: 6 * 1 * 5 * 5 = 150 Gewichte
    r = draw_index(gen, sum(groessen.values()))       # ein Element aus allen Elementen ziehen
    for s in schichten:                               # Schicht suchen, in der r liegt
        if r < groessen[s]:                           # r kleiner als die Schichtgröße: r liegt in dieser Schicht
            layer = s
            break
        r = r - groessen[s]                           # Ansonsten r um die Größe der Schicht verringern und nächste Schicht prüfen, r zählt ab nächster Schicht wieder von 0
    # Position r innerhalb der Schicht in die Indizes zerlegen (wie Zeile/Spalte aus laufender Nummer: r = k * in + dim1)
    ort = {}
    for name, obergrenze in reversed(list(grenzen[layer].items())):   # rückwärts: erst der letzte Index (ändert sich beim Durchzählen am schnellsten), zuletzt k; Conv-Schicht: dim3, dim2, dim1, k
        r, ort[name] = divmod(r, obergrenze)   # Rest = Index, Quotient = neues r für den nächsten Index; z. B. fc2: 14800 -> dim1 = 100, k = 49
                                               # ort[name] = Rest, r = Quotient

    # Startschritt: gleichverteilt innerhalb der Phase, umgerechnet in Epoche und Iteration
    iters_per_epoch = math.ceil(len(train_set) / batch_size)
    erster, letzter = phase_range(phase, epochs * iters_per_epoch, lr_schedule)   # erster und letzter Schritt der Phase
    step = erster + draw_index(gen, letzter - erster + 1)                         # zufälliger Schritt in der Phase, +1 da der letzte Schritt dazugehört
    epoch, iteration = step // iters_per_epoch + 1, step % iters_per_epoch        # Epoche und Iteration innerhalb der Epoche

    # Bit: gleichverteilt innerhalb der Gruppe oder fester Vertreter der Gruppe
    gruppe = BIT_GROUPS[bit_group]
    gezogenes_bit = gruppe[draw_index(gen, len(gruppe))]
    bit_pos = gezogenes_bit if bit_random else BIT_FIXED[bit_group]

    # Bild im Batch: nur Positionen, die es im Batch der Startiteration gibt (letzter Batch ggf. kleiner)
    if fault_class in (PreActivationFault, PostActivationFault, DataGradFault):   # nur diese haben sample_in_batch, die übrigen Orte gelten für den ganzen Batch
        letzter_batch = len(train_set) % batch_size or batch_size
        groesse = letzter_batch if iteration == iters_per_epoch - 1 else batch_size   # Startiteration ist der letzte Batch: nur in diesem ggf. kleineren Batch ziehen
        ort["sample_in_batch"] = draw_index(gen, groesse)

    return fault_class(epoch=epoch, iteration=iteration, layer=layer, bit_pos=bit_pos,
                       mode=mode, prob=prob, **ort)

# Zieht Liste von verschiedenen Fehlern
def draw_faults(anzahl, kampagnen_seed, model_name, **kwargs):
    # Zieht anzahl verschiedene Fehler einer Kampagne (ohne Zurücklegen: kein Fehler doppelt)
    # Eigener Generator je Kampagne: einmal angelegt, alle Ziehungen laufen nacheinander über ihn
    kampagnen_id = int.from_bytes(kampagnen_name(kampagnen_seed, kwargs).encode(), "big")   # Kampagne als Zahl (aus ihrem Namen), wie fehler_id
    gen = torch.Generator().manual_seed(seed_fuer(kampagnen_seed, "fehlerliste", kampagnen_id))   # eigene, unabhängige Zufallsfolge je Kampagne
    model = MODELS[model_name]()   # nur zum Auslesen der Schichtgrößen
    faults, namen = [], set()
    while len(faults) < anzahl:
        f = random_fault(gen=gen, model=model, **kwargs)
        if fault_name(f) not in namen:   # Fehler noch nicht gezogen?
            namen.add(fault_name(f))     # Fehlernamen merken
            faults.append(f)             # Fehler übernehmen
    return faults


# ===== Lauf und Experiment =====

# Hilfsfunktion für run_training: Vorabprüfung des Fehlers, bevor das Training startet
def validate_fault(fault, model, train_loader, epochs, batch_size):
    # 1. Zeitpunkt: Epoche und Iteration im gültigen Bereich
    if not (1 <= fault.epoch <= epochs and 0 <= fault.iteration < len(train_loader)):
        raise ValueError(f"Fehler in Epoche {fault.epoch}, Iteration {fault.iteration} gibt es nicht: "
                         f"Epochen 1–{epochs}, Iterationen 0–{len(train_loader) - 1} bei Batchgröße {batch_size}")

    # 2. Fehlermodell
    if fault.mode not in ("flip", "stuck0", "stuck1"):
        raise ValueError(f"Unbekanntes Fehlermodell: {fault.mode}")
    # prob gilt nur für Stuck-at; ein Bitflip ist transient und wirkt nur im Startschritt
    if fault.mode == "flip" and fault.prob != 1.0:
        raise ValueError("prob gilt nur für Stuck-at, ein Bitflip wirkt nur im Startschritt")
    # prob = 1 permanent, 0 < prob < 1 intermittierend
    if not 0 < fault.prob <= 1:
        raise ValueError("prob muss größer 0 und höchstens 1 sein (1 = permanent)")

    # 3. Bitposition
    if not 0 <= fault.bit_pos <= 31:
        raise ValueError(f"bit_pos {fault.bit_pos} gibt es nicht (0–31)")

    # 4. Fehlerort: Schicht und Index gegen das gebaute Modell
    grenzen = ortsbereiche(type(fault), model)
    if fault.layer not in grenzen:
        raise ValueError(f"layer {fault.layer} ist für {type(fault).__name__} nicht möglich, erlaubt: {list(grenzen)}")
    for name, obergrenze in grenzen[fault.layer].items():
        wert = getattr(fault, name)
        if wert is None or not 0 <= wert < obergrenze:   # None: dim2/dim3 fehlen, obwohl die Schicht eine Conv-Schicht ist
            raise ValueError(f"{name} = {wert} gibt es in Schicht {fault.layer} nicht (0–{obergrenze - 1})")
    for name in ("dim2", "dim3"):   # dim2/dim3 angegeben, obwohl die Schicht eine FC-Schicht ist
        if getattr(fault, name, None) is not None and name not in grenzen[fault.layer]:
            raise ValueError(f"{name} gibt es in Schicht {fault.layer} nicht (FC-Schicht), nur bei Conv-Schichten angeben")

    # 5. Bild im Batch (nur bei PreActivation, PostActivation, DataGrad)
    if hasattr(fault, "sample_in_batch"):
        if not 0 <= fault.sample_in_batch < batch_size:
            raise ValueError(f"sample_in_batch {fault.sample_in_batch} gibt es bei Batchgröße {batch_size} nicht (0–{batch_size - 1})")

        letzter_batch = len(train_loader.dataset) % batch_size or batch_size   # Rest 0 = letzter Batch ist voll, ansonsten ist er kleiner als batch_size

        # sample_in_batch liegt in der Startiteration außerhalb des (kleineren) letzten Batches
        sample_nicht_im_letzten_batch = fault.iteration == len(train_loader) - 1 and fault.sample_in_batch >= letzter_batch
        # Nach der Startiteration folgt keine Iteration mehr, in der der Fehler wirken könnte
        keine_weitere_iteration = fault.mode == "flip" or fault.epoch == epochs

        if sample_nicht_im_letzten_batch and keine_weitere_iteration:
            raise ValueError(f"Fehler in Epoche {fault.epoch}, Iteration {fault.iteration}: der letzte Batch hat nur {letzter_batch} Bilder, "
                             f"die Injektion würde nie stattfinden")

# Hauptfunktion für Trainingslauf und steuern der Fehlerinjektion sowie Logging und Ergebnisdateien
def run_training(model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate):
    # Kompletter Trainingslauf (Golden Run bei fault=None, sonst Fehlerlauf); Rückgabe: Verlauf (Zeilen) und Prüfsumme des Endmodells
    INJECTION_LOG.clear()   # Protokoll für diesen Lauf leeren

    # Alles, was vom Zufall abhängt, wird hier in immer derselben Reihenfolge angelegt
    # Globaler Zufallsgenerator von PyTorch: Startgewichte, Probedurchlauf von PyTorchFI
    torch.manual_seed(seed_fuer(seed, "init"))
    # Zufallsgenerator für den DataLoader (Reihenfolge der Daten)
    data_gen = torch.Generator().manual_seed(seed_fuer(seed, "daten"))
    # Zufallsgenerator für intermittierende Fehler (Stuck-at mit Wahrscheinlichkeit): das Auftrittsmuster gehört zum Fehler,
    # nicht zum Training, deshalb hängt sein Seed vom Trainings-Seed und vom Fehlernamen ab
    fehler_id = int.from_bytes(fault_name(fault).encode(), "big") # Fehlername in Zahl umwandeln, damit jeder Fehler seine eigene Zufallsfolge hat (aber selber Fehler immer dieselbe)
    fi_gen = torch.Generator().manual_seed(seed_fuer(seed, "fi", fehler_id)) #eigener Seed damit nicht dieselbe Zahlenfolge wie data_gen
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=data_gen)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)   # braucht keinen Generator, da kein Zufall

    model = MODELS[model_name]()

    # Vorabprüfung des Fehlers (nur Fehlerlauf)
    if fault is not None:
        validate_fault(fault, model, train_loader, epochs, batch_size)

    # PyTorchFI-Objekt, Aufruf wie im Beispiel von PyTorchFI:
    # https://colab.research.google.com/drive/1BMB4LbsTU_K_YXUFzRyfIynpGu5Yhr1Y#scrollTo=z9ZyhPGkP7b5
    pfi = fault_injection(model,
                          batch_size, # Batch Size
                          input_shape=list(train_set[0][0].shape),   # Form eines Trainingsbilds, bei MNIST [1, 28, 28]
                          layer_types=list(LAYER_TYPES),   # Conv- und FC-Schichten, gleiche Nummerierung wie fi_layers()
                          use_cuda=False,
                          )

    optimizer = torch.optim.SGD(model.parameters(),
                                lr=learning_rate, #Lernrate fest #Bzw. bei WSD die maximale Lernrate
                                #momentum=0.9
                                # Ohne Momentum: Jeder Schritt hängt nur vom aktuellen Gradienten ab; gewicht = gewicht − lr × gradient
                                # Mit Momentum: Gedächtnis über vorherige Gewichtsänderung v= 0.9 x v + gradient; gewicht = gewicht − lr × v
                                )

    #Lernratenplan. Bei "constant" kein Scheduler, Lernrate bleibt fest
    lr_scheduler = None
    if lr_schedule == "wsd":
        total_steps = epochs * len(train_loader)   # Trainingsschritte über alle Epochen
        # LambdaLR ruft die übergebene Funktion je Trainingsschritt mit genau einem Argument auf: dem Zählerstand (step)
        # wsd_factor braucht aber zwei Argumente (step, total_steps)
        # lambda step: wsd_factor(step, total_steps) ist eine temporäre Funktion mit einem Parameter,
        # die total_steps festhält und den Aufruf an wsd_factor weitergibt
        # LambdaLR setzt die Lernrate dann auf lr × wsd_factor(step)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: wsd_factor(step, total_steps))
            #Pytorch bringt unter torch.optim.lr_scheduler auch andere Scheduler

    rows = []
    for epoch in range(1, epochs + 1):
        saved_losses, aborted = train_one_epoch(model, train_loader, optimizer, epoch, pfi, fault, lr_scheduler, fi_gen)
        saved_accuracy = None if aborted else test_one_epoch(model, test_loader)

        #Losses je iteration (Batch) der Epoche speichern, enumerate erzeugt Tupel (Index, Wert) also (Iteration, Loss)
        # Test-Accuracy nur in der letzten Iteration der Epoche, sonst leer. Da TestAcc nach der letzten Iteration der Epoche berechnet
        last_i = len(saved_losses) - 1
        for i, loss in enumerate(saved_losses):
            acc = saved_accuracy if i == last_i else None
            rows.append({"epoch": epoch, "iteration": i, "loss": loss, "test_acc": acc})

        if aborted:
            break

    return rows, model_hash(model)

# Hilfsfunktion für run_experiment: Ergebnisordner für Golden Run und Fehlerläufe
# Ordnerstruktur: ergebnisse/<Trainingskonfiguration>/golden/ für den Golden Run,
# ergebnisse/<Trainingskonfiguration>/<Kampagne>/<Fehlerlauf>/ für jeden Fehlerlauf
def result_folder(model_name, seed, epochs, lr_schedule, batch_size, learning_rate):
    # Ein Ordner je Trainingskonfiguration; darin der Golden Run und alle Fehlerläufe, die mit ihm verglichen werden
    return Path("ergebnisse") / f"{model_name}_seed{seed}_epochs{epochs}_bs{batch_size}_lr-{lr_schedule}{learning_rate}"

# Pfade des Golden Runs: einer je Trainingskonfiguration, gilt für alle Kampagnen darunter
def golden_paths(folder):
    return {"ordner": folder / "golden",
            "modelleval": folder / "golden" / "golden_modelleval.csv",
            "lauf": folder / "golden" / "golden_lauf.json"}

# Pfade aller Dateien eines Fehlerlaufs: eigener Ordner je Lauf innerhalb seiner Kampagne
def result_paths(folder, kampagne, name):
    lauf_ordner = folder / kampagne / name
    return {"ordner": lauf_ordner,
            "modelleval": lauf_ordner / f"{name}_modelleval.csv",
            "injektionen": lauf_ordner / f"{name}_injektionen.csv",
            "lauf": lauf_ordner / f"{name}_lauf.json",
            "plot": lauf_ordner / f"{name}.png"}

# Einen Fehlerlauf durchführen und seine Dateien im Ordner der Kampagne speichern; fertige Läufe werden übersprungen
def run_experiment(model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, kampagne): 
    folder = result_folder(model_name, seed, epochs, lr_schedule, batch_size, learning_rate)
    golden = golden_paths(folder)
    if fault is not None:
        pfade = result_paths(folder, kampagne, fault_name(fault))
        if pfade["lauf"].exists():   # Lauf schon fertig -> bei Neustart überspringen
            print(f"Übersprungen (schon fertig): {fault_name(fault)}")
            return
        pfade["ordner"].mkdir(parents=True, exist_ok=True)   # Ordner des Laufs anlegen
        rows, hash_endmodell = run_training(model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate)
        save_rows(rows, pfade["modelleval"])
        save_injection_log(pfade["injektionen"])
        if PLOT:   # Diagramm Fehlerlauf gegen Golden Run, für den Massenlauf abgeschaltet
            plot_run(golden["modelleval"], pfade["modelleval"], fault, pfade["plot"])
        save_run_info(pfade["lauf"], model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, hash_endmodell)   # zuletzt: _lauf.json = Lauf vollständig fertig


# ===== Konfiguration und Versuchsmatrix =====

ANZAHL_PROZESSE = 6     # Anzahl Performance-Kerne (macOS: sysctl -n hw.perflevel0.physicalcpu)
PLOT = False            # True = je Fehlerlauf ein Diagramm (PNG) gegen den Golden Run speichern

MODELLE = ["mlp-784-300-10", "mlp-784-300-100-10"]#, "cnn-lenet5"]   # alle Modelle der Versuchsmatrix, je Modell eine Trainingskonfiguration

SEED = 10                # Trainings-Seed: Startgewichte, Reihenfolge der Daten, intermittierende Fehler
ANZAHL_EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-2    # maximale Lernrate bei WSD, sonst konstante Lernrate
LR_SCHEDULE = "wsd"     # "constant" oder "wsd"

KAMPAGNEN_SEED = 1      # Seed für die Ziehung der Fehlerliste, unabhängig vom Trainings-Seed
ANZAHL_FEHLER = 50       # Anzahl Fehlerläufe je Kampagne

# Versuchsmatrix: jede Kombination aus Fehlerort, Fehlermodell, Phase und Bitgruppe ist eine Kampagne
FEHLERORTE = [WeightFault, BiasFault, PreActivationFault, PostActivationFault,
              WeightGradFault, BiasGradFault, DataGradFault]
FEHLERMODELLE = [("flip", 1.0),                      # transient
                 ("stuck0", 1.0), ("stuck1", 1.0)]   # permanent
                 #("stuck0", 0.1), ("stuck1", 0.1)]   # intermittierend (flip mit prob < 1 gibt es nicht)
PHASEN = ["warmup", "stable", "decay"]               # WSD-Phasen; oder "gesamt"
BITGRUPPEN = ["vorzeichen", "exponent", "mantisse"]

KAMPAGNEN = []
for ort in FEHLERORTE:
    for mode, prob in FEHLERMODELLE:
        for phase in PHASEN:
            for bit_group in BITGRUPPEN:
                KAMPAGNEN.append(dict(fault_class=ort, mode=mode, prob=prob, phase=phase, bit_group=bit_group,
                                      bit_random=True,   # False = fester Vertreter der Gruppe, True = zufälliges Bit der Gruppe
                                      layer=None))     # None = zufällige Schicht, sonst feste Schicht

# Ein Fehlerlauf in einem eigenen Prozess (wird von ProcessPoolExecutor aufgerufen)
def run_script(model_name, fault, kampagne):
    run_experiment(model_name, SEED, fault, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE, kampagne)


# ===== Start =====

if __name__ == "__main__":
    # Ein Pool für alle Modelle und Kampagnen
    with ProcessPoolExecutor(max_workers=ANZAHL_PROZESSE) as pool:
        for model_name in MODELLE:   # äußere Schleife: je Modell eine Trainingskonfiguration
            folder = result_folder(model_name, SEED, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE)

            # Golden Run dieses Modells, bei jedem Start neu
            golden = golden_paths(folder)
            golden["ordner"].mkdir(parents=True, exist_ok=True)
            rows, hash_endmodell = run_training(model_name, SEED, None, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE)
            if golden["lauf"].exists():
                alter_hash = json.loads(golden["lauf"].read_text())["model_hash"]
                if alter_hash != hash_endmodell:
                    sys.exit(f"Golden Run von {model_name} weicht vom bisherigen ab: Ergebnisordner dieser Trainingskonfiguration umbenennen oder löschen, dann neu starten")
            save_rows(rows, golden["modelleval"])
            save_run_info(golden["lauf"], model_name, SEED, None, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE, hash_endmodell)

            # Streuung fehlerfreier Läufe dieses Modells, nur wenn noch nicht vorhanden
            if not (folder / "golden_streuung.json").exists():
                print(f"golden_streuung.json fehlt -> golden_streuung.py wird für {model_name} ausgeführt")
                subprocess.run([sys.executable, Path(__file__).with_name("golden_streuung.py"), model_name], check=True)

            # Kampagnen dieses Modells nacheinander, Läufe einer Kampagne parallel
            for kampagne in KAMPAGNEN:
                faults = draw_faults(ANZAHL_FEHLER, KAMPAGNEN_SEED, model_name, **kampagne,
                                     epochs=ANZAHL_EPOCHS, batch_size=BATCH_SIZE, lr_schedule=LR_SCHEDULE)
                name = kampagnen_name(KAMPAGNEN_SEED, kampagne)
                (folder / name).mkdir(parents=True, exist_ok=True)
                save_campaign(folder / name, KAMPAGNEN_SEED, ANZAHL_FEHLER, kampagne, faults)
                n = len(faults)
                list(pool.map(run_script, [model_name] * n, faults, [name] * n))   # je Lauf: Modell, Fehler, Kampagne
