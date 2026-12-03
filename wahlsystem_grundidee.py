
import numpy as np

rng = np.random.default_rng(42)

parteien = ["A", "B", "C", "D", "E"]
basis = np.array([0.35, 0.28, 0.20, 0.12, 0.05])

anzahl_wahlkreise = 100
sitze = 100

# D'Hondt-Verfahren
def dhondt(stimmen, sitze):
    ergebnis = np.zeros(len(stimmen), dtype=int)

    for _ in range(sitze):
        quotienten = stimmen / (ergebnis + 1)
        gewinner = np.argmax(quotienten)
        ergebnis[gewinner] += 1

    return ergebnis


# Ein fiktives Wahlszenario
def simuliere_wahl():
    # Regionale Unterschiede
    anteile = rng.dirichlet(basis * 30, size=100)

    # Je Wahlkreis 1000 Stimmen
    stimmen = np.array([
        rng.multinomial(1000, p) for p in anteile
    ])

    gesamt = stimmen.sum(axis=0)

    # Modell A: Verhältniswahl
    a = dhondt(gesamt, 100)

    # Modell B: Mehrheitswahl
    gewinner = np.argmax(stimmen, axis=1)
    b = np.bincount(gewinner, minlength=5)

    # Modell C: 50 Direkt- und 50 Listensitze
    auswahl = rng.choice(100, size=50, replace=False)
    direkt = np.bincount(
        gewinner[auswahl], minlength=5
    )
    c = direkt + dhondt(gesamt, 50)

    return gesamt, a, b, c


gesamt, a, b, c = simuliere_wahl()

print("Stimmen:", gesamt)
print("Verhältniswahl:", a)
print("Mehrheitswahl:", b)
print("Gemischtes System:", c)


import numpy as np

anzahl_simulationen = 1000

ergebnisse_a = []
ergebnisse_b = []
ergebnisse_c = []
stimmen_ergebnisse = []

for i in range(anzahl_simulationen):
    stimmen, a, b, c = simuliere_wahl()

    stimmen_ergebnisse.append(stimmen)
    ergebnisse_a.append(a)
    ergebnisse_b.append(b)
    ergebnisse_c.append(c)

# In NumPy-Arrays umwandeln
ergebnisse_a = np.array(ergebnisse_a)
ergebnisse_b = np.array(ergebnisse_b)
ergebnisse_c = np.array(ergebnisse_c)
stimmen_ergebnisse = np.array(stimmen_ergebnisse)

print("Simulationen abgeschlossen:", anzahl_simulationen)
print("Dimension der Ergebnisse:", ergebnisse_a.shape)


mittel_a = ergebnisse_a.mean(axis=0)
mittel_b = ergebnisse_b.mean(axis=0)
mittel_c = ergebnisse_c.mean(axis=0)

print("Durchschnittliche Sitzverteilung")
print()

for i, partei in enumerate(parteien):
    print(
        f"Partei {partei}: "
        f"Verhältniswahl = {mittel_a[i]:.2f}, "
        f"Mehrheitswahl = {mittel_b[i]:.2f}, "
        f"Gemischt = {mittel_c[i]:.2f}"
    )


import matplotlib.pyplot as plt

x = np.arange(len(parteien))
breite = 0.25

plt.figure(figsize=(10, 6))

plt.bar(x - breite, mittel_a, breite, label="Verhältniswahl")
plt.bar(x, mittel_b, breite, label="Mehrheitswahl")
plt.bar(x + breite, mittel_c, breite, label="Gemischt")

plt.xticks(x, parteien)
plt.xlabel("Partei")
plt.ylabel("Durchschnittliche Sitze")
plt.title("Vergleich der Wahlsysteme (1.000 Simulationen)")
plt.legend()
plt.tight_layout()
plt.show()
