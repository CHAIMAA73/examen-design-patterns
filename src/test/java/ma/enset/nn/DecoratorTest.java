package ma.enset.nn;

import ma.enset.nn.activation.Identity;
import ma.enset.nn.decorator.ClippingDecorator;
import ma.enset.nn.decorator.DropoutDecorator;
import ma.enset.nn.decorator.StatisticsDecorator;
import ma.enset.nn.model.HiddenLayer;
import ma.enset.nn.model.InputLayer;
import ma.enset.nn.model.Layer;
import ma.enset.nn.model.Neuron;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/** Tests du pattern Decorator. */
class DecoratorTest {

    private Layer layerWithOutputs() {
        // couche d'entrée : les sorties sont égales aux entrées
        return new InputLayer("in", 4);
    }

    @Test
    void clippingBorneLesSorties() {
        Layer l = new ClippingDecorator(layerWithOutputs(), 0, 1);
        assertArrayEquals(new double[]{0, 0.5, 1, 1}, l.forward(new double[]{-3, 0.5, 1, 7}), 1e-12);
    }

    @Test
    void dropoutNeChangeRienEnPrediction() {
        Layer l = new DropoutDecorator(layerWithOutputs(), 0.5, new Random(1));
        l.setTrainingMode(false);
        assertArrayEquals(new double[]{1, 2, 3, 4}, l.forward(new double[]{1, 2, 3, 4}), 1e-12);
    }

    @Test
    void dropoutAnnuleDesSortiesEnEntrainement() {
        Layer l = new DropoutDecorator(new InputLayer("in", 100), 0.5, new Random(1));
        l.setTrainingMode(true);
        double[] in = new double[100];
        java.util.Arrays.fill(in, 1);
        long zeros = java.util.Arrays.stream(l.forward(in)).filter(v -> v == 0).count();
        assertTrue(zeros > 30 && zeros < 70);
    }

    @Test
    void decorateursEmpilables() {
        HiddenLayer h = new HiddenLayer("h", 2, new Identity());
        Neuron src = new Neuron("s", 0, new Identity(), 0);
        for (Neuron n : h.getNeurons()) {
            src.connectTo(n, 1.0);
        }
        StatisticsDecorator stats = new StatisticsDecorator(h);
        Layer l = new ClippingDecorator(stats, -1, 1);
        assertArrayEquals(new double[]{1, 1}, l.forward(new double[]{5}), 1e-12);
        assertEquals(1, stats.getCalls());
        assertEquals(5.0, stats.getMax(), 1e-12);
        assertTrue(l.describe().contains("Statistics") && l.describe().contains("Clipping"));
    }
}
