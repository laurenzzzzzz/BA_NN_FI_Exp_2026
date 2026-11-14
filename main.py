#source .venv/bin/activate
import torch

torch.set_num_threads(1)   # 1 Thread pro Skript
from concurrent.futures import ProcessPoolExecutor

from torch.utils.data import DataLoader
from torchvision import transforms, datasets

import torch.nn as nn
import torch.nn.functional as F

from pytorchfi.core import fault_injection

import math
import csv, os, struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # Nur Datei generieren, keine GUI
import matplotlib.pyplot as plt

import json, hashlib
from dataclasses import dataclass, asdict

import numpy as np # Für mehrere Seed generierung aus einem Seed

import subprocess, sys

# Modelle

#Eine FC-Schicht (nn.Linear) ist die Gewichtsmatrix zwischen zwei Neuronenschichten
class MLP78430010010(nn.Module):
    # Aktivierungsfunktionen log_Softmax und Relu
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 300) # Jede Linear Schicht hat Gewichte und Biases, die trainiert werden.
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
        x = torch.flatten(x, 1) # vorher: [64, 1, 28, 28] 64 Bilder, 1 Kanal, 28 Zeilen, 28 Spalten, nachher: [64, 784] 64 Bilder, je eine lange Reihe aus 784 Zahlen
        x = self.fc1(x) # Neuronen im Hidden Layer 1 berechnen ihre Werte, Input: 784 Zahlen, Output: 300 Zahlen
        x = F.relu(x) # Aktivierungsfunktion ReLU (Rectified Linear Unit) auf die 300 Zahlen anwenden, negative Werte werden zu 0
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        output = F.log_softmax(x, dim=1) # Aktivierungsfunktion Softmax auf die 10 Zahlen anwenden, dim=1 bedeutet, dass die Softmax-Funktion auf die Spalten angewendet wird (also auf die 10 Zahlen je Bild)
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


# Modelle über  Namen auswählbar
MODELS = {
    "mlp784-300-10": MLP78430010,
    "mlp784-300-100-10": MLP78430010010,
}
############


#Dataclasses für die versch. Fehlerarten

##Basis-Klasse für die Fehlerarten
@dataclass(kw_only=True)
class FaultBase:
    mode: str = "flip"          # "flip", "stuck0" oder "stuck1" # STANDARTWERT BEI NICHTANGABE: FLIP
    prob: float = 1.0           # nur bei Stuck-at: Wahrscheinlichkeit je Iteration nach dem Startschritt; 1.0 = permanent, < 1 = intermittierend

@dataclass
class WeightFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int       # PyTorch-Layer-Nummer (0 = fc1, 1 = fc2, 2 = fc3)
    k: int           # welches Empfänger-Neuron (Ausgang dieser FC-Schicht, Zeile der Gewichtsmatrix)
    dim1: int        # welcher Sender-Neuron aus der Schicht davor (Eingang dieser FC-Schicht, Spalte der Gewichtsmatrix)
    bit_pos: int     # welches Bit verfälscht (31 = Vorzeichen, 30–23 = Exponent, 22–0 = Mantisse)
    
    #Gewichtsmatrix hat Form [Neuronen, Eingänge] also [k, dim1]

@dataclass
class BiasFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int    # Schicht
    neuron: int      # welches Neuron (hinter Ausgang der FCSchicht), dessen Bias verfälscht
    bit_pos: int     # welches Bit verfälscht

@dataclass
class PreActivationFault(FaultBase):
    # verfälscht die Ausgabe eines Wertes für eine Sample eines Neurons einer Linear-Schicht VOR Aktivierung (Prä-Aktivierung)
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int          # Schicht, deren Ausgabe verfälscht wird (0 = fc1, 1 = fc2, 2 = fc3)
    sample_in_batch: int   # Position des Beispiels (Bei MNIST Bild) im aktuellen Batch bei batch_size= 64: (0–63, im letzten Batch einer Epoche nur 0–31)
    neuron: int            # welches Neuron (hinter Ausgang der FCSchicht),
    bit_pos: int           # welches Bit verfälscht

@dataclass
class PostActivationFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int          # FC-Schicht, nach deren Aktivierung h verfälscht wird (auf Grafik h nach Aktivierung); nicht die letzte, da der Hook an fc_layer + 1 sitzt
    sample_in_batch: int   # Position des Beispiels (Bei MNIST Bild) im akutellen Batch
    neuron: int            # welches Neuron (hinter Ausgang der FC-Schicht), dessen h verfälscht wird
    bit_pos: int           # welches Bit verfälscht

#Gradientenfehler entsteht erst nach der Loss-Berechnung, sichtbar wird  also erst im Loss der nächsten Iteration
@dataclass
class WeightGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int    # FC Schicht
    k: int           # Empfänger Neuron (nach Ausgang dieser FC Schicht) (Zeile der Gewichtsmatrix)
    dim1: int        # Sender Neuron (vor Eingang in FC Schicht) (Spalte der Gewichtsmatrix)
    bit_pos: int     # welches Bit verfälscht

@dataclass
class BiasGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int    # FC-Schicht 
    neuron: int      # Neuron hinter Ausgang der FC-Schicht = Index in bias.grad (out_features)
    bit_pos: int     # welches Bit verfälscht

@dataclass
class DataGradFault(FaultBase):
    epoch: int       # in welcher Epoche ist Startschritt
    iteration: int   # in welcher Iteration (batch_idx) des Startschritt
    fc_layer: int          # FC-Schicht, in der das h hineingeht dessen Gradient verfälscht wird (also die nächste Schicht, die h als Eingang hat); ab 1, da fc1 die Bilder als Eingang hat
    sample_in_batch: int   # Position des Bilds im Batch
    dim1: int              # Neuron am Eingang von fc_layer, dessen Gradient ∂L/∂h verfälscht wird
    bit_pos: int           # welches Bit verfälscht

def fault_name(fault):
    # Dateiname für die Ergebnisse
    if fault is None:
        return "golden"
    zusatz = f"_{fault.mode}" if fault.prob == 1.0 else f"_{fault.mode}_{fault.prob}"
    if isinstance(fault, WeightFault):
        return f"weight_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_k{fault.k}_d{fault.dim1}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, BiasFault):
        return f"bias_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_n{fault.neuron}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, PreActivationFault):
        return f"preact_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_s{fault.sample_in_batch}_n{fault.neuron}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, PostActivationFault):
        return f"postact_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_s{fault.sample_in_batch}_n{fault.neuron}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, WeightGradFault):
        return f"wgrad_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_k{fault.k}_d{fault.dim1}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, BiasGradFault):
        return f"bgrad_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_n{fault.neuron}_b{fault.bit_pos}{zusatz}"
    if isinstance(fault, DataGradFault):
        return f"dgrad_e{fault.epoch}_i{fault.iteration}_FCL{fault.fc_layer}_s{fault.sample_in_batch}_d{fault.dim1}_b{fault.bit_pos}{zusatz}"



# Liefert Gültige Wertebereiche je Fehlerort 
def ortsbereiche(fault_klasse, linear_layers):
    # Erlaubte FC-Schichten einer Fault-Klasse und je Schicht die obere Grenze (exklusiv) jedes Index

    n = len(linear_layers)
    if fault_klasse is PostActivationFault:
        schichten = range(0, n - 1)    # nicht die letzte: Hook sitzt am Eingang von fc_layer + 1
    elif fault_klasse is DataGradFault:
        schichten = range(1, n)        # ab 1: der Eingang von fc1 sind die Bilder, dafür gibt es keinen Gradienten
    else:
        schichten = range(0, n)
    grenzen = {}
    for s in schichten:
        out_f, in_f = linear_layers[s].out_features, linear_layers[s].in_features 
        # .in_features ist  Anzahl  Eingänge, also wie viele Werte in Schicht hineingehen
        #.out_features ist  Anzahl  Ausgänge
        if fault_klasse in (WeightFault, WeightGradFault):
            grenzen[s] = {"k": out_f, "dim1": in_f}       # Zeile = Ausgang, Spalte = Eingang
        elif fault_klasse is DataGradFault:
            grenzen[s] = {"dim1": in_f}                   # Gradient am Eingang der Schicht
        else:                                             # Bias, Bias-Gradient, Prä- und Post-Aktivierung
            grenzen[s] = {"neuron": out_f}                # Neuron am Ausgang der Schicht
    return grenzen

############

# Fehlermodell
def apply_fault(x, bit, mode):
    y = x.detach().clone() #Lösen Wert aus Gradientenberechnung, Kopie erstellen, damit x unverändert bleibt
    bits = y.view(torch.int32) # Wert y als Ganzzahl interpretieren, da Bitoperationen auf Ganzzahlen durchgeführt werden müssen in pytorch
    if mode == "flip":
        bits ^= 1 << bit     # Bit kippen mittels XOR; ändert auch y, da bits und y denselben Speicher teilen
    elif mode == "stuck1":
        bits |= 1 << bit        # Bit auf 1 setzen
    elif mode == "stuck0":
        bits &= ~(1 << bit)   # Bit auf 0 setzen
    return y
############

# Fehlerort
def inject_weight_fault(model, pfi, fault):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]  # gleiche Reihenfolge wie PyTorchFI
    w = layers[fault.fc_layer].weight
    before = w[fault.k, fault.dim1].item()

    corrupt = pfi.declare_weight_fi(
        layer_num=[fault.fc_layer], k=[fault.k], dim1=[fault.dim1], dim2=[None], dim3=[None],
        function=lambda weight, idx: apply_fault(weight[idx], fault.bit_pos, fault.mode), # Lamba ist wie def Funktion Eingabe: (weigt, idx) -> Rückgabe: apply_fault(weight[idx], fault.bit_pos, fault.mode)
    )
    model.load_state_dict(corrupt.state_dict())

    print(f"Injektion: fc Layer {fault.fc_layer}, Gewicht [{fault.k}, {fault.dim1}], Bit {fault.bit_pos}: "
          f"{before:.6f} -> {w[fault.k, fault.dim1].item():.6e}")

    log_injection("Gewicht", f"{fault.k},{fault.dim1}", fault, before, w[fault.k, fault.dim1].item())

def inject_bias_fault(model, fault):
    # Bias direkt im Trainingsmodell verfälschen (reines PyTorch, PyTorchFI kann nur Gewichte)
    layers = []
    for m in model.modules(): # alle Bausteine des Modells durchgehen
        if isinstance(m, nn.Linear):   # nur Linear-Schichten behalten
            layers.append(m)
    b = layers[fault.fc_layer].bias # Bias-Vektor der Schich
    before = b[fault.neuron].item()

    with torch.no_grad(): # Parameter direkt ändern ohne PyTorch als Rechenschritt mitschreibt
        b[fault.neuron] = apply_fault(b[fault.neuron], fault.bit_pos, fault.mode)

    print(f"Injektion Bias: fc Layer {fault.fc_layer}, Neuron {fault.neuron}, Bit {fault.bit_pos}: "
          f"{before:.6f} -> {b[fault.neuron].item():.6e}")
    log_injection("Bias", f"{fault.neuron}", fault, before, b[fault.neuron].item())

def inject_pre_activation_fault(model, pfi, fault, images, labels):
    # Forward- und Backward-Pass mit Fehler in Netzeingabe, ersetzt den normalen Forward/Backward

    #Verfälschung eines einzelnen Werts: die Ausgabe eines Neurons einer Fully-Connected-
    #Schicht für ein Sample im Batch, während des Forward-Passes zwischen der Berechnung der
    #Schicht (gewichtete Summe + Bias) und der Aktivierungsfunktion (Prä-Aktivierung)
    def hook(_module, _inputs, output):
        # von PyTorchFI an jede Linear-Schicht der Kopie gehängt, von PyTorch im Forward-Pass nach jeder Linear-Schicht aufgerufen
        if pfi.get_current_layer() == fault.fc_layer:     # nur in der gewünschten Schicht
            before = output[fault.sample_in_batch, fault.neuron] # Lesen Wert Neuron für Sample im Batch vor Aktivierung
            after = apply_fault(before, fault.bit_pos, fault.mode) # Anwenden des Fehlers auf diesen Wert

            corrupted = output.detach().clone() # Kopie der Ausgabe der gesamten Schicht
            corrupted[fault.sample_in_batch, fault.neuron] = after   # gekippten Wert eintragen
            print(f"Injektion Prä-Aktivierung: fc Layer {fault.fc_layer}, Batch Sample {fault.sample_in_batch}, "
                  f"Neuron {fault.neuron}, Bit {fault.bit_pos}: {before.item():.6f} -> {after.item():.6e}")
            log_injection("Prä-Aktivierung", f"{fault.sample_in_batch},{fault.neuron}", fault, before.item(), after.item())
            pfi.updateLayer()
            return output - output.detach() + corrupted # Ausgabe der Schicht im Forward-Pass wird durch die Kopie ersetzt, die den Fehler enthält
        pfi.updateLayer() # Schichtzähler weiter, auch wenn nichts verfälscht wurde

    # Modell Kopie corrupt mit aktuellem Trainingsstand + Hook an jeder Linear-Schicht;
    # batch/layer_num/dim1 dienen nur der Grenzprüfung
    corrupt = pfi.declare_neuron_fi(batch=[fault.sample_in_batch], layer_num=[fault.fc_layer], dim1=[fault.neuron],
                                    dim2=[None], dim3=[None], function=hook)
    output = corrupt(images) # Forward durch die Kopie; Hook greift in jeder Neuronen Schicht (fc1, fc2, ....) nach der Netzeingabe vor der Aktiverungsfunktion
    loss = F.nll_loss(output, labels) # Loss berechnet mit dem verfälschten Wert
    loss.backward() # Backward durch die Kopie

    # Gradienten der Kopie (berechnet mit dem verfälschten Wert) ins Trainingsmodell übertragen, damit optimizer.step() sie verwendet
    for p, pc in zip(model.parameters(), corrupt.parameters()):
        p.grad = pc.grad

    return loss

def inject_post_activation_fault(model, fault, images, labels):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]

    def hook(_module, inputs):
        # inputs[0] = h = Aktivierungsfunktion(Ausgabe von layers[fault.fc_layer]), Form [Batch, out_features]
        h = inputs[0]
        corrupted = h.detach().clone()
        before = corrupted[fault.sample_in_batch, fault.neuron].item()
        corrupted[fault.sample_in_batch, fault.neuron] = apply_fault(corrupted[fault.sample_in_batch, fault.neuron], fault.bit_pos, fault.mode)
        log_injection("Post-Aktivierung", f"{fault.sample_in_batch},{fault.neuron}", fault, before, corrupted[fault.sample_in_batch, fault.neuron].item())
        print(f"Injektion Post-Aktivierung: fc Layer {fault.fc_layer}, Sample {fault.sample_in_batch}, Neuron {fault.neuron}, Bit {fault.bit_pos}: {before:.6e} -> {corrupted[fault.sample_in_batch, fault.neuron].item():.6e}")
        return (h - h.detach() + corrupted,)   # Wert = verfälscht, Gradient fließt unverändert zu h zurück

    # h existiert erst als Eingang der nächsten FC-Schicht, deshalb Hook an fc_layer + 1
    handle = layers[fault.fc_layer + 1].register_forward_pre_hook(hook)
    output = model(images)
    loss = F.nll_loss(output, labels)
    loss.backward()
    handle.remove()
    return loss

def inject_weight_grad_fault(model, fault):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    grad = layers[fault.fc_layer].weight.grad # Gewichtsgradient dL/dW von backward() gerade berechnet
    before = grad[fault.k, fault.dim1].item()
    grad[fault.k, fault.dim1] = apply_fault(grad[fault.k, fault.dim1], fault.bit_pos, fault.mode)
    print(f"Injektion Gewichtsgradient: fc Layer {fault.fc_layer}, Gradient [{fault.k}, {fault.dim1}], Bit {fault.bit_pos}: {before:.6e} -> {grad[fault.k, fault.dim1].item():.6e}")
    log_injection("Gewichtsgradient", f"{fault.k},{fault.dim1}", fault, before, grad[fault.k, fault.dim1].item())

def inject_bias_grad_fault(model, fault):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    grad = layers[fault.fc_layer].bias.grad # Bias-Gradient dL/db von backward() gerade berechnet
    before = grad[fault.neuron].item()
    grad[fault.neuron] = apply_fault(grad[fault.neuron], fault.bit_pos, fault.mode)
    print(f"Injektion Bias-Gradient: fc Layer {fault.fc_layer}, Neuron {fault.neuron}, Bit {fault.bit_pos}: {before:.6e} -> {grad[fault.neuron].item():.6e}")
    log_injection("Bias-Gradient", f"{fault.neuron}", fault, before, grad[fault.neuron].item())

def inject_data_grad_fault(model, fault, images, labels):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]

    def hook(_module, grad_input, _grad_output):
        # grad_input[0] = dL/dh, Gradient der Daten, die in diese FC-Schicht hineingehen, Form [Batch, in_features]
        g = grad_input[0].clone()
        before = g[fault.sample_in_batch, fault.dim1].item()
        g[fault.sample_in_batch, fault.dim1] = apply_fault(g[fault.sample_in_batch, fault.dim1], fault.bit_pos, fault.mode)
        print(f"Injektion Data Gradient: fc Layer {fault.fc_layer}, Sample {fault.sample_in_batch}, Eingang {fault.dim1}, Bit {fault.bit_pos}: {before:.6e} -> {g[fault.sample_in_batch, fault.dim1].item():.6e}")
        log_injection("Data Gradient", f"{fault.sample_in_batch},{fault.dim1}", fault, before, g[fault.sample_in_batch, fault.dim1].item())
        
        return (g,) #g, Tupel mit einem Element: Tensor g #ersetzt grad_input, wird so an die vorherige Schicht weitergereicht

    handle = layers[fault.fc_layer].register_full_backward_hook(hook)
    output = model(images)
    loss = F.nll_loss(output, labels)
    loss.backward()
    handle.remove()
    return loss
############


# Logging
# Protokoll der Injektionen des aktuellen Laufs (jeder Prozess hat seine eigene Liste)
INJECTION_LOG = []
CURRENT_STEP = {"epoch": 0, "iteration": 0}   # wird in train_one_epoch je Iteration gesetzt

def float_bits(v):
    # FP32-Bitmuster eines Werts als 32 Zeichen 0/1
    # wandelt Fließkommazahl (v) in ihre exakte 32-Bit-Binärdarstellung (IEEE 754) um und gibt diese als Text-String
    return f"{struct.unpack('<I', struct.pack('<f', v))[0]:032b}"

def log_injection(ort, index, fault, before, after):
    INJECTION_LOG.append({
        "epoch": CURRENT_STEP["epoch"], "iteration": CURRENT_STEP["iteration"],
        "ort": ort, "index": index, "bit": fault.bit_pos, "mode": fault.mode,
        "vorher": repr(before), "nachher": repr(after),
        "vorher_bits": float_bits(before), "nachher_bits": float_bits(after),
    })

def save_injection_log(path):
    fields = ["epoch", "iteration", "ort", "index", "bit", "mode", "vorher", "nachher", "vorher_bits", "nachher_bits"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(INJECTION_LOG)

# Laufinfos und Kampagne als JSON
# (nutzt phase_range und train_set, die weiter unten definiert sind; erst beim Aufruf benötigt)
# Hilfsfunktionen für die Ergebnisdateien

# Prüfsumme über den gesamten Modellzustand (Gewichte, Biases und ggf. weitere gespeicherte Werte):
# gleiche Prüfsumme = Endmodell bitgleich
def model_hash(model):
    return hashlib.sha256(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())).hexdigest()

# In welcher Phase des Lernratenplans liegt ein fortlaufender Trainingsschritt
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
            f"_{kampagne['bit_group']}_bitrand{kampagne['bit_random']}_fcl{kampagne['fc_layer']}_kseed{kampagnen_seed}")

# Kampagne (Einstellungen der Ziehung + Namen aller gezogenen Fehler) als kampagne.json im Kampagnenordner ablegen
def save_campaign(kampagnen_ordner, kampagnen_seed, anzahl, kampagne, faults):
    info = {**kampagne, "fault_class": kampagne["fault_class"].__name__,
            "kampagnen_seed": kampagnen_seed, "anzahl": anzahl,
            "fehler": [fault_name(f) for f in faults]}
    with open(kampagnen_ordner / "kampagne.json", "w") as f:
        json.dump(info, f, indent=2)

# Einstellungen, Fehler und Prüfsumme des Endmodells eines Laufs (Teil einer Kamapgne) als JSON 
def save_run_info(path, model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, hash_endmodell):
    info = {"model_name": model_name, "seed": seed, "epochs": epochs, "lr_schedule": lr_schedule,
            "batch_size": batch_size, "learning_rate": learning_rate, "model_hash": hash_endmodell}
    if fault is not None:
        iters_pro_epoche = math.ceil(len(train_set) / batch_size)
        startschritt = (fault.epoch - 1) * iters_pro_epoche + fault.iteration
        info["fehlerklasse"] = type(fault).__name__
        info["fehler"] = asdict(fault)                       # alle Felder des Fehlers, z. B. fc_layer, k, dim1, bit_pos, mode, prob
        info["startschritt"] = startschritt
        info["phase"] = phase_von_schritt(startschritt, epochs * iters_pro_epoche, lr_schedule)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)

######
def save_rows(rows, path):
    # Ergebnisse in csv Datei speichern
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "iteration", "loss", "test_acc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Gespeichert: {path}")

def read_rows(path):
    # Liest eine Ergebnis-CSV: Loss je Iteration, Epoche je Iteration, Test-Accuracy je Epoche
    losses, epochs, accs = [], [], {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            losses.append(float(r["loss"]))  # "nan" und "inf" werden korrekt zu float
            epochs.append(int(r["epoch"]))
            if r["test_acc"] != "":  # nur in der letzten Iteration jeder Epoche gefüllt
                accs[int(r["epoch"])] = float(r["test_acc"])
    return losses, epochs, accs

def plot_run(golden_path, fault_path, fault, out):
    # Vergleicht Fehlerlauf mit Golden Run und speichert Diagramm als PNG
    g_loss, g_epochs, g_acc = read_rows(golden_path)
    f_loss, _, f_acc = read_rows(fault_path)

    # Fortlaufende x-Achse: Zeilennummer in der CSV (beide Dateien haben dieselbe Reihenfolge)
    x_golden = range(len(g_loss))
    x_fehler = range(len(f_loss))

    # Abweichung je Iteration; zip hört beim kürzeren Lauf auf (Fehlerlauf bei Abbruch)
    delta = [abs(f - g) for f, g in zip(f_loss, g_loss)]

    # Injektionszeitpunkt auf der fortlaufenden Achse
    iters_pro_epoche = g_epochs.count(1)
    inj_x = (fault.epoch - 1) * iters_pro_epoche + fault.iteration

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

    #out = Path(fault_path).with_suffix(".png")  # gleicher Name wie die CSV
    #out = Path(fault_path).parent / f"{fault_name(fault)}.png" 
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)  # sonst bleiben in einer Schleife alle Figuren im Speicher
    print(f"Gespeichert: {out}")
############






# Hilfsfunktionen für die Fehlerinjektion
# Entscheidet ob Fehler in dieser Epoche u Iteration injiziert, abhängig von Fehlerart (transient, permanent, intermittent)
def fault_active(fault, epoch, batch_idx, iters_per_epoch, fi_gen):
    if fault is None:
        return False
    step = (epoch - 1) * iters_per_epoch + batch_idx # Trainingsschritt fortlaufend
    start = (fault.epoch - 1) * iters_per_epoch + fault.iteration
    if step < start:
        return False
    if step == start:
        return True # im ersten Schritt wirkt Fehler immer
    if fault.mode == "flip":
        return False  # Bitflip = transient: nur im Startschritt
    if fault.prob == 1.0:
        return True  # Stuck-at mit prob 1 = permanent
    return torch.rand(1, generator=fi_gen).item() < fault.prob   # Stuck-at mit prob < 1 = intermittierend

# Hilfsfunktionen für Modell Training

# Phasengrenzen des WSD-Plans errechnen 
def wsd_boundaries(total_steps, warmup=0.05, decay=0.10): #5% Warmup, 10% Decay
    warmup_steps = round(warmup * total_steps)
    decay_steps = round(decay * total_steps)
    decay_start = total_steps - decay_steps
    return warmup_steps, decay_steps, decay_start

# WSD = Warmup, Stable, Decay, Lernratenplan: linearer Anstieg in Warmup-Phase, dann konstante Lernrate, dann lineares Abfallen in Decay-Phase
def wsd_factor(step, total_steps):
    # Faktor für die Lernrate in Iteration step (0 ... total_steps-1), wird mit der maximalen Lernrate multipliziert
    warmup_steps, decay_steps, decay_start = wsd_boundaries(total_steps)
    if step < warmup_steps: #Schritt ist in Warmup-Phase
        return (step + 1) / warmup_steps          # Warmup: linear von klein bis 1
    if step < decay_start:
        return 1.0                                # Stable: volle Lernrate
    return (total_steps - step) / decay_steps     # Decay: linear von 1 Richtung 0


def train_one_epoch(model, train_loader, optimizer, epoch, pfi, fault=None, lr_scheduler=None, fi_gen=None):
    # Training mit Verlustfunktion negative Log-Likelihood Loss (NLLLoss) 
    model.train() # Trainingsmodus aktivieren 
    saved_losses = []
    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()               # alte Gradienten Buffer leeren
        CURRENT_STEP["epoch"], CURRENT_STEP["iteration"] = epoch, batch_idx   # für das Injektionsprotokoll

        fault_now = fault_active(fault, epoch, batch_idx, len(train_loader), fi_gen) # True, wenn in dieser Epoche und Iteration ein Fehler injiziert werden soll
        # "Defekte Stelle" im Batch: Ist der Batch kleiner, liegt dort kein Bild -> in diesem Schritt kein Fehler
        if fault_now and hasattr(fault, "sample_in_batch") and fault.sample_in_batch >= images.shape[0]:
            fault_now = False


        #FI - Gewichte/Bias: vor dem Forward-Pass dieser Iteration (= nach step() der vorherigen)
        if fault_now and isinstance(fault, WeightFault):
            inject_weight_fault(model, pfi, fault)
        if fault_now and isinstance(fault, BiasFault):
            inject_bias_fault(model, fault)

        # FI - Prä Aktivierungen: Forward/Backward mit Fehler statt normalem Forward/Backward
        if fault_now and isinstance(fault, PreActivationFault):
            loss = inject_pre_activation_fault(model, pfi, fault, images, labels)

        # FI - Post Aktivierung: im Forward-Pass, zwischen Aktivierung und nächster FC-Schicht
        elif fault_now and isinstance(fault, PostActivationFault):
            loss = inject_post_activation_fault(model, fault, images, labels)

        # FI - Data Gradient: eigener Forward/Backward statt normalem; der Hook verfälscht dL/dh während backward(),
        elif fault_now and isinstance(fault, DataGradFault):
            loss = inject_data_grad_fault(model, fault, images, labels)

        

        else:
            output = model(images)              # Forward: Batchsize, Ergebnisswerte; Liefert also für 64 Bilder jeweils 10 Ergebnisswerte[64, 10]
            loss = F.nll_loss(output, labels)   # wie falsch?, Loss berechnen mit negative Log-Likelihood, labels sind die richtigen Ziffern, output die Vorhersagen des Modells
            loss.backward()                     # Gradienten für alle Parameter

        # FI - Gewichtsgradient: nach backward(), vor step()
        if fault_now and isinstance(fault, WeightGradFault):
            inject_weight_grad_fault(model, fault)

        # FI - Biasgradient: nach backward(), vor step()
        if fault_now and isinstance(fault, BiasGradFault):
            inject_bias_grad_fault(model, fault)


        lr_now = optimizer.param_groups[0]["lr"]   # Lernrate dieser Iteration (für die Ausgabe)
        optimizer.step()                    # Gewichte anpassen

        # Defekte Speicherzelle: auch der vom Update geschriebene Wert kann das festgehaltene Bit nicht ändern, deshalb wird es nach dem Update hier nochmal "gestuckt"
        if fault_now and fault.mode in ("stuck0", "stuck1") and isinstance(fault, WeightFault):
            inject_weight_fault(model, pfi, fault)
        if fault_now and fault.mode in ("stuck0", "stuck1") and isinstance(fault, BiasFault):
            inject_bias_fault(model, fault)


        if lr_scheduler is not None:
            lr_scheduler.step() #Iterationszähler für Lernratenplan erhöhen u. ggf. Lernrate anpassen und in Optimizer eintragen


        saved_losses.append(loss.item())

        if batch_idx % 100 == 0:
            print(f"Epoche {epoch} | Iteration {batch_idx} | LR {lr_now:.6f}  | Loss {loss.item():.4f}")


        # Trainingsabbruch bei NaN oder inf
        if not math.isfinite(loss.item()):        # NaN oder inf
            print(f"Abbruch: Loss {loss.item()} in Epoche {epoch}, Iteration {batch_idx}")
            return saved_losses, True # True = abgebrochen
    

    return saved_losses, False # False = nicht abgebrochen

def test_one_epoch(model, test_loader):
    model.eval() # Testmodus aktivieren
    correct_images = 0
    with torch.no_grad(): # keine Gradientenberechnung, da wir nur testen
        for images, labels in test_loader:
            output = model(images) # output hat die Form [Batchsize, 10] also für jedes Bild 10 Ergebnisswerte
            pred = output.argmax(dim=1) # argmax gibt Index größten Wertes zurück, also vorhergesagte Ziffer, dim=1 Ergebnis je Zeile also Bild jede Spalte prüfen
            #Vegleichen Label mit Vorhersage   
            correct_images = correct_images + (pred == labels).sum().item()
    
    saved_accuracy = correct_images / len(test_loader.dataset)
    print(f"Test-Accuracy: {saved_accuracy:.2%}")
    return saved_accuracy

############

# Daten für Trainings- und Testlauf laden
# Daten (enthalten keinen Zufall deshalb nur einmal geladen)

#https://github.com/pytorch/examples/blob/main/mnist/main.py
transform = transforms.Compose([
    transforms.ToTensor(), #Daten in Tensor umwandeln
    transforms.Normalize((0.1307,), (0.3081,)),
])
#MNIST Datensatz (Schon in Trainings und Testdaten aufgeteilt, 60k Trainingsbilder, 10k Testbilder)
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST("./data", train=False, transform=transform)


############



# Seeds für Zufallsgeneratoren
# Je Zweck  eigener Seed, abgeleitet aus Basis-Seed + Zweck über SeedSequence,
# damit sich  Zufallsfolgen weder innerhalb eines Laufs noch über Läufe hinweg überschneiden
# https://numpy.org/doc/stable/reference/random/parallel.html
ZWECK = {"init": 0, "daten": 1, "fi": 2, "fehlerliste": 3}   # neue Zwecke nur hinten anfügen, sonst ändern sich die Seeds

def seed_fuer(seed, zweck, *zusatz):
    # zusatz: weitere Zahlen, die in den Seed eingehen sollen (z. B. die Fehler-ID)
    return int(np.random.SeedSequence([ZWECK[zweck], seed, *zusatz]).generate_state(1)[0])

############

# Zufällige Fehlerliste erzeugen, die in run_experiment() abgearbeitet wird

# Fest gewählt werden Fehlerort (Fault-Klasse), Fehlermodell (mode, prob), (WSD)-Phase und Bitgruppe;
# zufällig gezogen werden Schicht (falls nicht vorgegeben), Startschritt in  Phase, Bit in Gruppe und konkrete Element (k, dim1 ,.... je nach Ort)

# Erster und letzter fortlaufender Trainingsschritt einer Phase des WSD Lernratenplans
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

#Zufallszahl 0 ... anzahl-1 aus übergebenen Generator ziehen
def draw_index(gen, anzahl):
    # gleichverteilte ganze Zahl 0 ... anzahl-1 aus dem übergebenen Generator
    return int(torch.randint(anzahl, (1,), generator=gen))

#Generiert einen Zufälligen Fehler
def random_fault(fault_class, gen, model, *, mode, prob=1.0, phase, bit_group, bit_random,
                 epochs, batch_size, lr_schedule, fc_layer=None):
    # Zieht einen gültigen Fehler
    # Es wird immer in derselben Reihenfolge gleich oft gezogen (Ort, Schritt, Bit, Bild),
    # damit die Schalter fc_layer und bit_random die übrigen Ziehungen nicht verschieben
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    grenzen = ortsbereiche(fault_class, linear_layers)

  
    # Ort (Schicht + Element): gleichverteilt über alle Elemente der erlaubten Schichten,
    # große Schichten werden dadurch entsprechend ihrer Größe häufiger getroffen; bei vorgegebener Schicht nur in dieser
    if fc_layer is not None and fc_layer not in grenzen:
        raise ValueError(f"fc_layer {fc_layer} ist für {fault_class.__name__} nicht möglich, erlaubt: {list(grenzen)}")
    schichten = [fc_layer] if fc_layer is not None else list(grenzen) # Erlaubte Schichten der Fault-Klasse, falls fc_layer vorgegeben nur diese
    groessen = {} # Speichert die Anzahl Elemente (Abhängig vom Fehlerort also Bias, Gewichte,..) je Schicht als Dictionary z.B: k * dim1{0: 235200, 1: 3000, 2: 10} für fc1, fc2, fc3
    for s in schichten:
        groessen[s] = math.prod(grenzen[s].values())  # Grenzen der Schicht multiplizieren, z. B. fc1: 300 * 784 = 235200 Gewichte
    r = draw_index(gen, sum(groessen.values()))       # ein Element aus allen Elementen ziehen
    for s in schichten:                               # Schicht suchen, in der r liegt
        if r < groessen[s]: # r kleiner als Schichtgröße dann ist r in dieser Schicht
            fc_layer = s
            break
        r = r - groessen[s] # Ansonsten r um die Größe der Schicht verringern und nächste Schicht prüfen, r zählt ab nächster Schicht wieder von 0
    # Position r innerhalb der Schicht in die Indizes zerlegen (wie Zeile/Spalte aus laufender Nummer: r = k * in + dim1)
    ort = {}
    for name, obergrenze in reversed(list(grenzen[fc_layer].items())): # rückwärts: erst dim1 (ändert sich beim Durchzählen am schnellsten), dann k  
        r, ort[name] = divmod(r, obergrenze) # Rest = Index, Quotient = neues r für den nächsten Index; z. B. fc2: 14800 -> dim1 = 100, k = 49
                                             # ort[name] = Rest, r = Quotient


    # Startschritt: gleichverteilt innerhalb der Phase, umgerechnet in Epoche und Iteration
    iters_pro_epoche = math.ceil(len(train_set) / batch_size)
    erster, letzter = phase_range(phase, epochs * iters_pro_epoche, lr_schedule) #Ersten und Letzten Schritt der WSD-Phase 
    step = erster + draw_index(gen, letzter - erster + 1)                       # Zufälliger Schritt innerhalb der Phase, +1 da letzter Schritt inklusiv
    epoch, iteration = step // iters_pro_epoche + 1, step % iters_pro_epoche   # Epoche und Iteration innerhalb der Epoche errechnen

 
    # Bit: gleichverteilt innerhalb der Gruppe oder fester Vertreter der Gruppe
    gruppe = BIT_GROUPS[bit_group]
    gezogenes_bit = gruppe[draw_index(gen, len(gruppe))]
    bit_pos = gezogenes_bit if bit_random else BIT_FIXED[bit_group]

    # Bild im Batch: nur Positionen, die es im Batch der Startiteration gibt (letzter Batch ggf. kleiner)
    if fault_class in (PreActivationFault, PostActivationFault, DataGradFault): # Nur diese haben sample_in_batch, die anderen wirken auf alle Elemente der Schicht
        letzter_batch = len(train_set) % batch_size or batch_size
        groesse = letzter_batch if iteration == iters_pro_epoche - 1 else batch_size # Wenn Startiteration letzter Batch und dieser nicht voll dann nur in diesem kleinen Batch ziehen, sonst volle Batchgröße
        ort["sample_in_batch"] = draw_index(gen, groesse)

    return fault_class(epoch=epoch, iteration=iteration, fc_layer=fc_layer, bit_pos=bit_pos,
                       mode=mode, prob=prob, **ort)

# Zieht Liste von verschiedenen Fehlern
def draw_faults(anzahl, kampagnen_seed, model_name, **kwargs):
    # Zieht anzahl verschiedene Fehler (ohne Zurücklegen: kein Fehler doppelt)
    # Eigener Generator für Fehlerliste: einmal je Kampagne angelegt, alle Ziehungen laufen nacheinander über ihn
    #gen = torch.Generator().manual_seed(seed_fuer(kampagnen_seed, "fehlerliste"))
    kampagnen_id = int.from_bytes(kampagnen_name(kampagnen_seed, kwargs).encode(), "big")   # Kampagne als Zahl (aus ihrem Namen), wie fehler_id
    gen = torch.Generator().manual_seed(seed_fuer(kampagnen_seed, "fehlerliste", kampagnen_id))   # eigene, unabhängige Zufallsfolge je Kampagne
    model = MODELS[model_name]()   # nur zum Auslesen Schichtgrößen
    faults, namen = [], set()
    while len(faults) < anzahl:
        f = random_fault(gen=gen, model=model, **kwargs)
        if fault_name(f) not in namen: # Fehler noch nicht gezogen?
            namen.add(fault_name(f)) # Fehler-Namen merken
            faults.append(f) # Fehler übernehmen
    return faults

############

# Experimentdurchführung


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
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    grenzen = ortsbereiche(type(fault), linear_layers)
    if fault.fc_layer not in grenzen:
        raise ValueError(f"fc_layer {fault.fc_layer} ist für {type(fault).__name__} nicht möglich, erlaubt: {list(grenzen)}")
    for name, obergrenze in grenzen[fault.fc_layer].items():
        wert = getattr(fault, name)
        if not 0 <= wert < obergrenze:
            raise ValueError(f"{name} = {wert} gibt es in FC-Schicht {fault.fc_layer} nicht (0–{obergrenze - 1})")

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
    #  kompletter Trainingslauf (Golden Run bei fault=None, sonst Fehlerlauf)
    
    INJECTION_LOG.clear()   # Protokoll für diesen Lauf leeren
    
    # Alles was vom Zufall abhängt wird hier angelegt immer selbe Reihenfolge

    ##Globaler Zufallsgenerator PyTorch: Startgewichte, Probedurchlauf von PyTorchFI,..
    torch.manual_seed(seed_fuer(seed, "init"))
    ##Zufallsgenerator für DataLoader
    data_gen = torch.Generator().manual_seed(seed_fuer(seed, "daten"))

    ##Zufallsgenerator für Fehlerinjektion genutzt für Wahrscheinlichkeit bei intermittierenden Fehlern (Stuck-at)

    #Auftrittsmuster intermittierender Fehler gehört zum Fehler, nicht zum Training
    fehler_id = int.from_bytes(fault_name(fault).encode(), "big") # Fehlername in Zahl umwandeln, damit jeder Fehler seine eigene Zufallsfolge hat (aber selber Fehler immer dieselbe)
    fi_gen = torch.Generator().manual_seed(seed_fuer(seed, "fi", fehler_id)) #eigener Seed damit nicht dieselbe Zahlenfolge wie data_gen
    # Ist Abhängig von SEED und Fehlername

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=data_gen)
    test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False) # brauch kein generator da kein Zufall


    # Modell
    model = MODELS[model_name]()

    # Vorabprüfung des Fehlers (nur Fehlerlauf)
    if fault is not None:
        validate_fault(fault, model, train_loader, epochs, batch_size)

    #FI objekt #https://colab.research.google.com/drive/1BMB4LbsTU_K_YXUFzRyfIynpGu5Yhr1Y#scrollTo=z9ZyhPGkP7b5
    ##The most important information here is the table listed under "Layer Info". This table provides the values that can be used in the next section to specify where an error can be injected into.
    pfi = fault_injection(model,
                          batch_size, # Batch Size
                          input_shape=[1,28,28], #Eingabeschicht
                          layer_types=[torch.nn.Linear],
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
        total_steps = epochs * len(train_loader)   # Iterationen über alle Epochen
        # LambdaLR ruft die übergebene Funktion pro Iteration mit genau einem Argument auf: Zählerstand (step) -> Trainingsiteration
        # wsd_factor braucht aber zwei Argumente (step, total_steps)
        # lambda step: wsd_factor(step, total_steps) ist eine temporäre Funktion mit einem Parameter
        # die total_steps festhält und den Aufruf an wsd_factor weitergibt.
        # LambdaLR setzt die Lernrate dann auf lr × wsd_factor(step).
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: wsd_factor(step, total_steps))
            #Pytorch bringt unter torch.optim.lr_scheduler auch andere Scheduler


    rows = []
    for epoch in range (1, epochs + 1):
        saved_losses, aborted = train_one_epoch(model, train_loader, optimizer, epoch, pfi, fault, lr_scheduler, fi_gen)
        saved_accuracy = None if aborted else test_one_epoch(model, test_loader)

        #Losses je iteration (Batch) der Epoche speichern, enumerate erzeugt Tupel (Index, Wert) also (Iteration, Loss)
        # Test-Accuracy nur in der letzten Iteration der Epoche, sonst leer. Da TestAcc nach der letzten Iteration der Epoche berechnet
        last_i = len(saved_losses) - 1
        for i, l in enumerate(saved_losses):
            acc = saved_accuracy if i == last_i else None
            rows.append({"epoch": epoch, "iteration": i, "loss": l, "test_acc": acc})

        if aborted:
            break

    return rows, model_hash(model)


# Hilfsfunktion für run_experiment: Ergebnisordner für Golden Run und Fehlerläufe
def result_folder(model_name, seed, epochs, lr_schedule, batch_size, learning_rate):
    # Ein Ordner je Einstellung; darin der Golden Run und alle Fehlerläufe, die mit ihm verglichen werden
    return Path("ergebnisse") / f"{model_name}_seed{seed}_epochs{epochs}_bs{batch_size}_lr-{lr_schedule}{learning_rate}"

# Ordnerstruktur: ergebnisse/<Trainingskonfiguration>/golden/
#                 ergebnisse/<Trainingskonfiguration>/<Kampagne>/<Fehlerlauf>/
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


# Hauptfunktion für Experiment: Golden Run und Fehlerlauf starten, Ergebnisse speichern, ...
def run_experiment(model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, kampagne):
    # Ein Ordner je Modell, Seed, Epochen, Lernratenplan, Batchgröße und Lernrate, ....
    # Darin liegt der Golden Run und alle Fehlerläufe, die mit ihm verglichen werden.
    folder = result_folder(model_name, seed, epochs, lr_schedule, batch_size, learning_rate)
    golden = golden_paths(folder)
    # Fehlerlauf
    if fault is not None:
        pfade = result_paths(folder, kampagne, fault_name(fault))
        if pfade["lauf"].exists(): # Lauf schon fertig -> bei Neustart überspringen
            print(f"Übersprungen (schon fertig): {fault_name(fault)}")
            return
        pfade["ordner"].mkdir(parents=True, exist_ok=True)       # Ordner des Laufs anlegen
        rows, hash_endmodell = run_training(model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate)
        save_rows(rows, pfade["modelleval"])
        save_injection_log(pfade["injektionen"])
        #plot_run(golden["modelleval"], pfade["modelleval"], fault, pfade["plot"])
        save_run_info(pfade["lauf"], model_name, seed, fault, epochs, lr_schedule, batch_size, learning_rate, hash_endmodell) # ZULETZT: _lauf.json = Lauf vollständig fertig

############




# =============================================================================
# Modell u Lauf festlegen und starten
# =============================================================================
ANZAHL_PROZESSE = 6 #Anzahl Performence Kerne unter macOS sysctl -n hw.perflevel0.physicalcpu

#MODEL_NAME = "mlp784-300-100-10"
MODELLE = ["mlp784-300-10", "mlp784-300-100-10"]   # alle Modelle der Versuchsmatrix,

SEED = 5 #Seed für Initialisierung der Gewichte, Zufallsgeneratoren für DataLoader
ANZAHL_EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-2 #Maximale Lernrate bei WSD, sonst konstante Lernrate
LR_SCHEDULE = "wsd"   # "constant" oder "wsd"

KAMPAGNEN_SEED = 1      # Seed für die Ziehung der Fehlerliste, unabhängig vom Trainings-Seed
ANZAHL_FEHLER = 50 # Anzahl Fehlerläufe dieser Kampagne

# KAMPAGNE = dict(fault_class=PostActivationFault,
#                 mode="stuck1", prob=0.1,     # Fehlermodell: "flip", "stuck0", "stuck1"; prob nur bei Stuck-at (1.0 = permanent)
#                 phase="warmup",              # WSD-Phasen: "warmup", "stable", "decay" ; oder "gesamt"
#                 bit_group="exponent",        # "vorzeichen", "exponent" oder "mantisse"
#                 bit_random=False,            # False = fester Vertreter der Gruppe, True = zufälliges Bit der Gruppe
#                 fc_layer=None)               # None = zufällige Schicht, sonst feste FC-Schicht

# FAULTS = draw_faults(ANZAHL_FEHLER, KAMPAGNEN_SEED, MODEL_NAME, **KAMPAGNE,
#                      epochs=ANZAHL_EPOCHS, batch_size=BATCH_SIZE, lr_schedule=LR_SCHEDULE)
# KAMPAGNEN_NAME = kampagnen_name(KAMPAGNEN_SEED, KAMPAGNE)   # Ordner, in dem die Läufe dieser Kampagne landen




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
                                      fc_layer=None))     # None = zufällige Schicht, sonst feste FC-Schicht

















#fault = None # nur Golden Run

# FAULTS = [
#     WeightFault(epoch=3, iteration=500, fc_layer=2, k=6, dim1=40, bit_pos=30),
#     WeightFault(epoch=3, iteration=500, fc_layer=0, k=0, dim1=406, bit_pos=31),
#     BiasFault(epoch=5, iteration=937, fc_layer=2, neuron=3, bit_pos=30),
#     PreActivationFault(epoch=1, iteration=100, fc_layer=2, sample_in_batch=0, neuron=3, bit_pos=30),
#     PostActivationFault(epoch=3, iteration=500, fc_layer=1, sample_in_batch=0, neuron=3, bit_pos=30),
#     WeightGradFault(epoch=3, iteration=500, fc_layer=0, k=0, dim1=406, bit_pos=30),
#     BiasGradFault(epoch=3, iteration=500, fc_layer=2, neuron=3, bit_pos=31),
#     DataGradFault(epoch=3, iteration=500, fc_layer=2, sample_in_batch=0, dim1=3, bit_pos=30),
#     WeightFault(epoch=5, iteration=700, fc_layer=1, k=3, dim1=0, bit_pos=22),
#     BiasFault(epoch=1, iteration=100, fc_layer=0, neuron=3, bit_pos=26),
#     PostActivationFault(epoch=3, iteration=500, fc_layer=0, sample_in_batch=45, neuron=63, bit_pos=28),   # Kollaps
#     PostActivationFault(epoch=5, iteration=600, fc_layer=0, sample_in_batch=46, neuron=231, bit_pos=27),  # dauerhaft schlechter
#     PostActivationFault(epoch=3, iteration=500, fc_layer=0, sample_in_batch=45, neuron=63, bit_pos=27),   # zum Vergleich: erholt sich

#     # Neue Modi
#     WeightFault(epoch=3, iteration=500, fc_layer=0, k=0, dim1=406, bit_pos=29, timing="permanent", mode="stuck1"),  # T1: Bit schon 1 -> keine Abweichung
#     WeightFault(epoch=3, iteration=500, fc_layer=0, k=0, dim1=406, bit_pos=29, timing="permanent", mode="stuck0"),  # T2: Gewicht dauerhaft ~0
#     BiasFault(epoch=3, iteration=500, fc_layer=0, neuron=3, bit_pos=22, timing="permanent", mode="stuck1"),         # T3: Abweichung ab 2376
#     PostActivationFault(epoch=3, iteration=500, fc_layer=0, sample_in_batch=45, neuron=63, bit_pos=27, timing="permanent"),  # T5: wiederholter Bitflip, Vergleich mit transient
#     WeightGradFault(epoch=3, iteration=500, fc_layer=0, k=0, dim1=406, bit_pos=22, timing="permanent", mode="stuck1"),     # T6: Abweichung ab 2377
#     DataGradFault(epoch=3, iteration=500, fc_layer=2, sample_in_batch=0, dim1=3, bit_pos=27, timing="intermittent", prob=0.05),  # T7: Abweichung ab 2377
#     PreActivationFault(epoch=3, iteration=500, fc_layer=2, sample_in_batch=0, neuron=3, bit_pos=26, timing="intermittent", prob=0.05, mode="stuck1"),  # T8: Abweichung ab 2376
# ]

# FAULTS = [
#     # Gewicht
#     WeightFault(epoch=4, iteration=800, fc_layer=1, k=3, dim1=0, bit_pos=22, mode="stuck1"),                                   # permanent
#     WeightFault(epoch=4, iteration=800, fc_layer=0, k=0, dim1=406, bit_pos=22, mode="stuck0", prob=0.1),                       # intermittierend
#     # Bias
#     BiasFault(epoch=4, iteration=800, fc_layer=0, neuron=3, bit_pos=22, mode="stuck0"),                                        # permanent
#     BiasFault(epoch=4, iteration=800, fc_layer=2, neuron=3, bit_pos=22, mode="stuck1", prob=0.1),                              # intermittierend
#     # Prä-Aktivierung
#     PreActivationFault(epoch=4, iteration=800, fc_layer=2, sample_in_batch=45, neuron=3, bit_pos=22, mode="stuck1"),           # permanent
#     PreActivationFault(epoch=4, iteration=800, fc_layer=1, sample_in_batch=10, neuron=7, bit_pos=26, mode="stuck1", prob=0.1), # intermittierend
#     # Post-Aktivierung
#     PostActivationFault(epoch=4, iteration=800, fc_layer=0, sample_in_batch=45, neuron=63, bit_pos=22, mode="stuck1"),         # permanent
#     PostActivationFault(epoch=4, iteration=800, fc_layer=1, sample_in_batch=5, neuron=20, bit_pos=27, mode="stuck1", prob=0.1),# intermittierend
#     # Gewichtsgradient
#     WeightGradFault(epoch=4, iteration=800, fc_layer=0, k=0, dim1=406, bit_pos=22, mode="stuck0"),                             # permanent
#     WeightGradFault(epoch=4, iteration=800, fc_layer=2, k=6, dim1=40, bit_pos=26, mode="stuck1", prob=0.1),                    # intermittierend
#     # Bias-Gradient
#     BiasGradFault(epoch=4, iteration=800, fc_layer=2, neuron=3, bit_pos=22, mode="stuck1"),                                    # permanent
#     BiasGradFault(epoch=4, iteration=800, fc_layer=1, neuron=5, bit_pos=26, mode="stuck1", prob=0.1),                          # intermittierend
#     # Data Gradient
#     DataGradFault(epoch=4, iteration=800, fc_layer=2, sample_in_batch=50, dim1=3, bit_pos=22, mode="stuck1"),                  # permanent
#     DataGradFault(epoch=4, iteration=800, fc_layer=1, sample_in_batch=3, dim1=100, bit_pos=27, mode="stuck0", prob=0.1),       # intermittierend
# ]

# Hilfsfunktionen für parallele Ausführung der Fehlerläufe
# def run_script(fault):
#     run_experiment(MODEL_NAME, SEED, fault, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE, KAMPAGNEN_NAME)

def run_script(model_name, fault, kampagnen_name):
    run_experiment(model_name, SEED, fault, ANZAHL_EPOCHS, LR_SCHEDULE, BATCH_SIZE, LEARNING_RATE, kampagnen_name)


############


if __name__ == "__main__":
    # Ein Pool für alle Modelle und Kampagnen
    with ProcessPoolExecutor(max_workers=ANZAHL_PROZESSE) as pool:
        for model_name in MODELLE:                       # äußere Schleife: je Modell eine Trainingskonfiguration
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
            for KAMPAGNE in KAMPAGNEN:
                FAULTS = draw_faults(ANZAHL_FEHLER, KAMPAGNEN_SEED, model_name, **KAMPAGNE,
                                     epochs=ANZAHL_EPOCHS, batch_size=BATCH_SIZE, lr_schedule=LR_SCHEDULE)
                KAMPAGNEN_NAME = kampagnen_name(KAMPAGNEN_SEED, KAMPAGNE)
                (folder / KAMPAGNEN_NAME).mkdir(parents=True, exist_ok=True)
                save_campaign(folder / KAMPAGNEN_NAME, KAMPAGNEN_SEED, ANZAHL_FEHLER, KAMPAGNE, FAULTS)
                n = len(FAULTS)
                list(pool.map(run_script, [model_name] * n, FAULTS, [KAMPAGNEN_NAME] * n))   # je Lauf: Modell, Fehler, Kampagne