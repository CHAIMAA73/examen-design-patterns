package ma.enset.nn;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.activation.ActivationFunctionFactory;
import ma.enset.nn.activation.Identity;
import ma.enset.nn.activation.Sigmoid;
import ma.enset.nn.activation.SoftMax;
import ma.enset.nn.legacy.LegacyActivationAdapter;
import ma.enset.nn.legacy.OldStepFunction;
import ma.enset.nn.model.Neuron;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Tests Strategy, Adapter et Factory. */
class ActivationFunctionTest {

    @Test
    void sigmoidEtIdentity() {
        assertEquals(0.5, new Sigmoid().activate(0), 1e-12);
        assertEquals(0.25, new Sigmoid().derivative(0), 1e-12);
        assertEquals(3.7, new Identity().activate(3.7), 1e-12);
    }

    @Test
    void softmaxDonneUneDistribution() {
        double[] p = new SoftMax().activate(new double[]{1, 2, 3});
        assertEquals(1.0, p[0] + p[1] + p[2], 1e-12);
        assertTrue(p[2] > p[1] && p[1] > p[0]);
    }

    @Test
    void strategieInterchangeableSurUnNeurone() {
        Neuron n = new Neuron("n", 0, new Sigmoid(), 0);
        n.setSum(0);
        assertEquals(0.5, n.activate(), 1e-12);
        n.setActivationFunction(new Identity());
        assertEquals(0.0, n.activate(), 1e-12);
    }

    @Test
    void adapterRendCompatibleLAncienneFonction() {
        ActivationFunction f = new LegacyActivationAdapter(new OldStepFunction(0.5f));
        assertEquals(0.0, f.activate(0.2), 0);
        assertEquals(1.0, f.activate(0.9), 0);
        assertTrue(f.getName().contains("OLD_STEP"));
    }

    @Test
    void factoryCreeLesFonctions() {
        assertTrue(ActivationFunctionFactory.create("sigmoid") instanceof Sigmoid);
        assertTrue(ActivationFunctionFactory.create("STEP") instanceof LegacyActivationAdapter);
        assertThrows(IllegalArgumentException.class, () -> ActivationFunctionFactory.create("inconnue"));
    }
}
