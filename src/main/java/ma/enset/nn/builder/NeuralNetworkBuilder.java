package ma.enset.nn.builder;

import ma.enset.nn.NeuralNetwork;
import ma.enset.nn.activation.ActivationFunctionFactory;
import ma.enset.nn.model.HiddenLayer;
import ma.enset.nn.model.InputLayer;
import ma.enset.nn.model.Layer;
import ma.enset.nn.model.OutputLayer;
import ma.enset.nn.observer.NetworkObserver;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.UnaryOperator;

/**
 * Amélioration - pattern BUILDER : construction fluide et lisible
 * d'un réseau (couches, fonctions d'activation, décorateurs, observateurs).
 */
public class NeuralNetworkBuilder {

    private final String name;
    private Long seed;
    private Layer input;
    private final List<Layer> hidden = new ArrayList<>();
    private Layer output;
    private final List<UnaryOperator<Layer>> pendingDecorators = new ArrayList<>();
    private final List<Integer> decoratorTargets = new ArrayList<>();
    private final List<NetworkObserver> observers = new ArrayList<>();

    private NeuralNetworkBuilder(String name) {
        this.name = name;
    }

    public static NeuralNetworkBuilder create(String name) {
        return new NeuralNetworkBuilder(name);
    }

    public NeuralNetworkBuilder seed(long seed) {
        this.seed = seed;
        return this;
    }

    public NeuralNetworkBuilder inputLayer(int size) {
        this.input = new InputLayer("input", size);
        return this;
    }

    public NeuralNetworkBuilder hiddenLayer(int size, String activation) {
        hidden.add(new HiddenLayer("hidden" + (hidden.size() + 1), size,
                ActivationFunctionFactory.create(activation)));
        return this;
    }

    public NeuralNetworkBuilder outputLayer(int size, String activation) {
        this.output = new OutputLayer("output", size, ActivationFunctionFactory.create(activation));
        return this;
    }

    /** Décore la couche d'indice donné (0 = entrée) après construction. */
    public NeuralNetworkBuilder decorate(int layerIndex, UnaryOperator<Layer> decorator) {
        decoratorTargets.add(layerIndex);
        pendingDecorators.add(decorator);
        return this;
    }

    public NeuralNetworkBuilder observer(NetworkObserver observer) {
        observers.add(observer);
        return this;
    }

    public NeuralNetwork build() {
        if (input == null || output == null) {
            throw new IllegalStateException("Les couches d'entrée et de sortie sont obligatoires");
        }
        NeuralNetwork network = seed == null ? new NeuralNetwork(name) : new NeuralNetwork(name, new Random(seed));
        observers.forEach(network::addObserver);
        network.addLayer(input);
        hidden.forEach(network::addLayer);
        network.addLayer(output);
        for (int i = 0; i < pendingDecorators.size(); i++) {
            network.decorateLayer(decoratorTargets.get(i), pendingDecorators.get(i));
        }
        return network;
    }
}
