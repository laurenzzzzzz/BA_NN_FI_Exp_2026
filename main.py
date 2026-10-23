#source .venv/bin/activate
import torch

from torch.utils.data import DataLoader
from torchvision import transforms, datasets

import torch.nn as nn
import torch.nn.functional as F

from pytorchfi.core import fault_injection

class LeNet300100(nn.Module):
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



def flip_bit(x, bit):
    #Kippt Bit "bit" in jedem Wert von x (float32). Gibt eine Kopie zurück, x bleibt unverändert
    y = x.detach().clone() #Lösen Wert aus Gradientenberechnung, Kopie erstellen, damit x unverändert bleibt
    bits = y.view(torch.int32) # Wert y als Ganzzahl interpretieren, da Bitoperationen auf Ganzzahlen durchgeführt werden müssen in pytorch
    bits ^= 1 << bit # Bit kippen mittels XOR; ändert auch y, da bits und y denselben Speicher teilen
    return y

def weight_bitflip(weight, idx):
    #Anbindung für declare_weight_fi: PyTorchFI übergibt (Gewichtstensor, Position)
    return flip_bit(weight[idx], BIT_POS).item()


def train_one_epoch(model, train_loader, optimizer, epoch):
    # Training mit Verlustfunktion negative Log-Likelihood Loss (NLLLoss) 
    model.train() # Trainingsmodus aktivieren 
    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()               # alte Gradienten Buffer leeren
        output = model(images)              # Forward: Batchsize, Ergebnisswerte Liefert also für 64 Bilder jeweils 10 Ergebnisswerte[64, 10]
        loss = F.nll_loss(output, labels)   # wie falsch?, Loss berechnen mit negative Log-Likelihood, labels sind die richtigen Ziffern, output die Vorhersagen des Modells
        loss.backward()                     # Gradienten für alle Parameter
        optimizer.step()                    # Gewichte anpassen

        #FI
        if INJECT and epoch == INJECT_EPOCH and batch_idx == INJECT_ITER:
            corrupt = pfi.declare_weight_fi(layer_num=[0], k=[0], dim1=[5],
                                            dim2=[None], dim3=[None], function=weight_bitflip)
            # layer 0 = fc1, k=0 Neuron 0, dim1=5 Pixel 5 (Neuron 5) von Eingangsschicht, Also Gewicht zwischen Neuron 5 von Eingangsschicht und Neuron 0 von HL1, value neuer Wert
            model.load_state_dict(corrupt.state_dict())   # Fehler ins Trainingsmodell übernehmen
            print(f"Injektion: fc1.weight[0,5] = {model.fc1.weight[0,5].item()}")


        if batch_idx % 100 == 0: #Ausgabe alle 100 Batches
            print(f"Epoche {epoch} | Iteration {batch_idx} | Loss {loss.item():.4f}")

def test_one_epoch(model, test_loader):
    model.eval() # Testmodus aktivieren
    correct_images = 0
    with torch.no_grad(): # keine Gradientenberechnung, da wir nur testen
        for images, labels in test_loader:
            output = model(images) # output hat die Form [Batchsize, 10] also für jedes Bild 10 Ergebnisswerte
            pred = output.argmax(dim=1) # argmax gibt Index größten Wertes zurück, also vorhergesagte Ziffer, dim=1 Ergebnis je Zeile also Bild jede Spalte prüfen
            #Vegleichen Label mit Vorhersage   
            correct_images = correct_images + (pred == labels).sum().item()
    print(f"Test-Accuracy: {correct_images / len(test_loader.dataset):.2%}")

# Setzen Seed für Reproduzierbarkeit
##Globalers Zufallsgenerator PyTorch
torch.manual_seed(5) # Seed für Initialisierung, Gewichte, ...

##Zufallsgenerator für DataLoader
data_gen = torch.Generator().manual_seed(5)  

##Zufallsgenerator für Fehlerinjektion
fi_gen = torch.Generator().manual_seed(5)



#https://github.com/pytorch/examples/blob/main/mnist/main.py
#Daten für Modell
transform = transforms.Compose([
    transforms.ToTensor(), #Daten in Tensor umwandeln
    transforms.Normalize((0.1307,), (0.3081,)),
])
#MNIST Datensatz (Schon in Trainings und Testdaten aufgeteilt, 60k Trainingsbilder, 10k Testbilder)
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST('./data', train=False,transform=transform)


train_loader = DataLoader(train_set, batch_size=64, shuffle=True, generator=data_gen)
test_loader  = DataLoader(test_set, batch_size=1000, shuffle=False) # brauch kein generator da kein Zufall


# Model prep
lenet300100 = LeNet300100()
#print(lenet300100)


#FI objekt
pfi= fault_injection(lenet300100, 
                     64, # Batch Size
                     input_shape=[1,28,28], #Eingabeschicht
                     layer_types=[torch.nn.Linear],
                     use_cuda=False,
                     )
pfi.print_pytorchfi_layer_summary()
#The most important information here is the table listed under "Layer Info". This table provides the values that can be used in the next section to specify where an error can be injected into.
#https://colab.research.google.com/drive/1BMB4LbsTU_K_YXUFzRyfIynpGu5Yhr1Y#scrollTo=z9ZyhPGkP7b5




#params = list(lenet300100.parameters())
#print("Number of parameters in the model:", len(params))
#print("Size of the first parameter (conv1's .weight):", params[0].size())
optimizer = torch.optim.SGD(lenet300100.parameters(), 
                            lr=1e-2, #Lernrate fest
                            #momentum=0.9 
                            # Ohne Momentum: Jeder Schritt hängt nur vom aktuellen Gradienten ab; gewicht = gewicht − lr × gradient
                            # Mit Momentum: Gedächtnis über vorherige Gewichtsänderung v= 0.9 x v + gradient; gewicht = gewicht − lr × v
                            )



INJECT = True # False = Golden Run
INJECT_EPOCH = 1
INJECT_ITER = 500


BIT_POS = 31   # welches Bit kippt: 31 = Vorzeichen, 30–23 = Exponent, 22–0 = Mantisse


for epoch in range (1, 2):
    train_one_epoch(lenet300100, train_loader, optimizer, epoch)
    test_one_epoch(lenet300100, test_loader)

