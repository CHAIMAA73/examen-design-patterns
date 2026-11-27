# Examen Design Patterns — Réseau de neurones artificiels (Java)

**Chaimaa Zandar** — Filière GLSID, ENSET Mohammedia

Modélisation et implémentation orientée objet d'un réseau de neurones entièrement connecté
(couche d'entrée, couches cachées, couche de sortie), en appliquant des design patterns
et la programmation orientée aspect (AspectJ).

## Design patterns appliqués

| Exigence de l'énoncé | Pattern | Classes principales |
|---|---|---|
| a. Famille de fonctions d'activation interchangeables | **Strategy** | `ActivationFunction`, `Sigmoid`, `Identity`, `SoftMax`, `ReLU`, `Tanh`, `Neuron` |
| b. Adapter une ancienne fonction d'activation | **Adapter** | `OldActivationFunction`, `OldStepFunction`, `LegacyActivationAdapter` |
| c. États Construction / Training / Trained | **State** | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState` |
| d. Notifier le tableau de bord à chaque changement d'état | **Observer** | `NetworkSubject`, `NetworkObserver`, `Dashboard`, `TrainingStatistics` |
| e. Ajouter dynamiquement des fonctionnalités aux couches | **Decorator** | `Layer`, `LayerDecorator`, `DropoutDecorator`, `ClippingDecorator`, `StatisticsDecorator` |
| f. Aspect de journalisation de toutes les méthodes | **AOP (AspectJ)** | `LoggingAspect` |
| g. Aspect de sécurité | **AOP (AspectJ)** | `SecurityAspect`, `@Secured`, `SecurityContext` |

### Améliorations (question 4)

| Pattern | Rôle |
|---|---|
| **Builder** | `NeuralNetworkBuilder` : construction fluide du réseau |
| **Factory** | `ActivationFunctionFactory` : création des fonctions d'activation par nom |
| **Template Method** | `AbstractLayer.forward()` : algorithme de propagation commun |
| **Singleton** | `SecurityContext` : contexte de sécurité unique |
| **Memento** | `NetworkMemento` / `ModelCheckpoint` : sauvegarde et restauration des poids (meilleure epoch) |

## Diagramme de classes

![Diagramme de classes](docs/class-diagram.png)

## Structure

```
src/main/java/ma/enset/nn
├── NeuralNetwork.java          # contexte State, sujet Observer, originator Memento
├── Main.java                   # démonstration
├── activation/                 # Strategy + Factory
├── legacy/                     # Adapter
├── model/                      # Neuron, Connection, Layer, couches (Template Method)
├── decorator/                  # Decorator
├── state/                      # State
├── observer/                   # Observer (Dashboard)
├── memento/                    # Memento
├── builder/                    # Builder
├── security/                   # @Secured, SecurityContext (Singleton)
├── aspects/                    # LoggingAspect, SecurityAspect
├── logging/                    # configuration du journal (logs/application.log)
└── training/                   # TrainingConfig
src/test/java/ma/enset/nn       # 22 tests JUnit 5
docs/                           # diagrammes + rapport PDF
```

## Exécution

```bash
mvn clean test          # compilation avec tissage AspectJ + 22 tests JUnit
mvn exec:java           # démonstration (Main)
```

Comptes de démonstration : `admin / admin123` (ADMIN, USER) et `user / user123` (USER).

