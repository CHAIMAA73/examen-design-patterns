package ma.enset.nn.state;

import ma.enset.nn.NeuralNetwork;
import ma.enset.nn.model.Layer;
import ma.enset.nn.training.TrainingConfig;

/**
 * Pattern STATE : chaque état décide si une opération est permise
 * et effectue les transitions.
 *   CONSTRUCTION --train()/fit()--> TRAINING --(fin)--> TRAINED
 *   TRAINED --train()/fit()--> TRAINING (ré-entraînement)
 */
public interface NetworkState {

    String getName();

    void addLayer(NeuralNetwork network, Layer layer);

    void train(NeuralNetwork network, double[][] inputs, double[][] targets, TrainingConfig config);

    double[] predict(NeuralNetwork network, double[] input);
}
