package ma.enset.nn;

import ma.enset.nn.builder.NeuralNetworkBuilder;

/** Données et réseau communs aux tests. */
final class TestData {

    static final double[][] X = new double[8][];
    static final double[][] Y = new double[8][];

    static {
        for (int i = 0; i < 8; i++) {
            double a = (i >> 2) & 1;
            double b = (i >> 1) & 1;
            double c = i & 1;
            X[i] = new double[]{a, b, c};
            Y[i] = (a + b + c >= 2) ? new double[]{1, 0} : new double[]{0, 1};
        }
    }

    private TestData() {
    }

    static NeuralNetwork network352() {
        return NeuralNetworkBuilder.create("test").seed(42)
                .inputLayer(3).hiddenLayer(5, "sigmoid").outputLayer(2, "softmax").build();
    }
}
