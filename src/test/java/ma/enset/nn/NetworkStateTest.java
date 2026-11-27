package ma.enset.nn;

import ma.enset.nn.model.HiddenLayer;
import ma.enset.nn.activation.Sigmoid;
import ma.enset.nn.observer.Dashboard;
import ma.enset.nn.observer.NetworkEvent;
import ma.enset.nn.observer.TrainingStatistics;
import ma.enset.nn.security.SecurityContext;
import ma.enset.nn.training.TrainingConfig;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.OutputStream;
import java.io.PrintStream;
import java.util.List;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

/** Tests State, Observer, Memento et apprentissage. */
class NetworkStateTest {

    @BeforeEach
    void login() {
        SecurityContext.getInstance().login("admin", "admin123");
    }

    @Test
    void etatInitialConstructionEtPredictInterdit() {
        NeuralNetwork n = TestData.network352();
        assertEquals("CONSTRUCTION", n.getStateName());
        assertThrows(IllegalStateException.class, () -> n.predict(new double[]{1, 0, 1}));
    }

    @Test
    void trainPasseParTrainingPuisTrained() {
        NeuralNetwork n = TestData.network352();
        TrainingStatistics stats = new TrainingStatistics();
        n.addObserver(stats);
        n.train(TestData.X, TestData.Y, TrainingConfig.defaults().epochs(200).learningRate(0.1));
        List<String> states = stats.getStateEvents().stream().map(NetworkEvent::getNewState)
                .collect(Collectors.toList());
        assertEquals(List.of("TRAINING", "TRAINED"), states);
        assertEquals("TRAINED", n.getStateName());
        assertEquals(200, stats.getLossHistory().size());
    }

    @Test
    void fitEntraineAvecLesParametresParDefaut() {
        NeuralNetwork n = TestData.network352();
        n.fit(TestData.X, TestData.Y);
        assertEquals("TRAINED", n.getStateName());
        assertEquals(2, n.predict(new double[]{1, 1, 0}).length);
    }

    @Test
    void ajoutDeCoucheInterditApresEntrainement() {
        NeuralNetwork n = TestData.network352();
        n.fit(TestData.X, TestData.Y);
        assertThrows(IllegalStateException.class, () -> n.addLayer(new HiddenLayer("h", 2, new Sigmoid())));
    }

    @Test
    void leReseauApprendLeVoteMajoritaire() {
        NeuralNetwork n = TestData.network352();
        n.train(TestData.X, TestData.Y, TrainingConfig.defaults().epochs(5000).learningRate(0.1));
        int correct = 0;
        for (int i = 0; i < TestData.X.length; i++) {
            double[] p = n.predict(TestData.X[i]);
            assertEquals(1.0, p[0] + p[1], 1e-9); // sortie SoftMax
            if ((p[0] > p[1]) == (TestData.Y[i][0] == 1)) {
                correct++;
            }
        }
        assertEquals(8, correct);
    }

    @Test
    void lesPoidsRestentDansZeroUn() {
        NeuralNetwork n = TestData.network352();
        n.train(TestData.X, TestData.Y, TrainingConfig.defaults().epochs(500).learningRate(2.0));
        for (double w : n.save().getWeights()) {
            assertTrue(w >= 0 && w <= 1);
        }
    }

    @Test
    void dashboardEstNotifie() {
        NeuralNetwork n = TestData.network352();
        Dashboard d = new Dashboard(new PrintStream(OutputStream.nullOutputStream()), 100);
        n.addObserver(d);
        n.fit(TestData.X, TestData.Y);
        n.predict(new double[]{0, 0, 0});
        assertEquals("TRAINED", d.getCurrentState());
        assertEquals(1, d.getPredictions());
    }

    @Test
    void mementoRestaureLesPoids() {
        NeuralNetwork n = TestData.network352();
        n.fit(TestData.X, TestData.Y);
        var snapshot = n.save();
        double[] ref = n.predict(new double[]{0, 1, 1});
        n.train(TestData.X, TestData.Y, TrainingConfig.defaults().epochs(30).learningRate(5).restoreBestWeights(false));
        n.restore(snapshot);
        assertArrayEquals(ref, n.predict(new double[]{0, 1, 1}), 1e-12);
    }
}
