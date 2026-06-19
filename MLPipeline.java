import java.io.*;
import java.util.*;

public class MLPipeline {

    static final double LEARNING_RATE = 0.0001;
    static final int EPOCHS = 10000;
    static final double TRAIN_RATIO = 0.8;

    public static void main(String[] args) throws IOException {

        List<double[]> data = loadCSV("house_data.csv");

        System.out.println("Loaded " + data.size() + " records.");

        double[] sizes = data.stream().mapToDouble(r -> r[0]).toArray();
        double[] prices = data.stream().mapToDouble(r -> r[1]).toArray();

        double maxSize = Arrays.stream(sizes).max().getAsDouble();
        double maxPrice = Arrays.stream(prices).max().getAsDouble();

        for (int i = 0; i < sizes.length; i++) {
            sizes[i] /= maxSize;
            prices[i] /= maxPrice;
        }

        int trainSize = (int)(sizes.length * TRAIN_RATIO);

        double[] xTrain = Arrays.copyOfRange(sizes, 0, trainSize);
        double[] yTrain = Arrays.copyOfRange(prices, 0, trainSize);

        double[] xTest = Arrays.copyOfRange(sizes, trainSize, sizes.length);
        double[] yTest = Arrays.copyOfRange(prices, trainSize, prices.length);

        System.out.println("Training samples: " + trainSize);
        System.out.println("Testing samples: " + (sizes.length - trainSize));

        double m = 0.0;
        double b = 0.0;

        int n = xTrain.length;

        for (int epoch = 0; epoch < EPOCHS; epoch++) {

            double dM = 0;
            double dB = 0;

            for (int i = 0; i < n; i++) {

                double predicted = m * xTrain[i] + b;
                double error = predicted - yTrain[i];

                dM += error * xTrain[i];
                dB += error;
            }

            m -= (LEARNING_RATE * dM / n);
            b -= (LEARNING_RATE * dB / n);

            if (epoch % 1000 == 0) {
                double mse = calculateMSE(xTrain, yTrain, m, b);
                System.out.printf("Epoch %d | MSE: %.6f%n", epoch, mse);
            }
        }

        double testMSE = calculateMSE(xTest, yTest, m, b);

        System.out.printf("\nFinal Test MSE: %.6f%n", testMSE);
        System.out.printf("Model: price = %.4f * size + %.4f%n", m, b);

        saveModel(m, b, maxSize, maxPrice);

        System.out.println("Model saved to model.txt");

        double inputSize = 1500;

        double predictedPrice =
                predict(inputSize, m, b, maxSize, maxPrice);

        System.out.printf(
                "\nPrediction: A %.0f sqft house costs approx. $%.2f%n",
                inputSize,
                predictedPrice
        );
    }

    static List<double[]> loadCSV(String filename) throws IOException {

        List<double[]> data = new ArrayList<>();

        BufferedReader br = new BufferedReader(new FileReader(filename));

        String line;

        br.readLine();

        while ((line = br.readLine()) != null) {

            String[] parts = line.split(",");

            double x = Double.parseDouble(parts[0].trim());
            double y = Double.parseDouble(parts[1].trim());

            data.add(new double[]{x, y});
        }

        br.close();

        return data;
    }

    static double calculateMSE(
            double[] x,
            double[] y,
            double m,
            double b) {

        double sum = 0;

        for (int i = 0; i < x.length; i++) {

            double diff = (m * x[i] + b) - y[i];

            sum += diff * diff;
        }

        return sum / x.length;
    }

    static void saveModel(
            double m,
            double b,
            double maxSize,
            double maxPrice) throws IOException {

        PrintWriter pw = new PrintWriter("model.txt");

        pw.println("slope=" + m);
        pw.println("intercept=" + b);
        pw.println("maxSize=" + maxSize);
        pw.println("maxPrice=" + maxPrice);

        pw.close();
    }

    static double predict(
            double sizeSqft,
            double m,
            double b,
            double maxSize,
            double maxPrice) {

        double normalizedSize = sizeSqft / maxSize;

        double normalizedPrice = m * normalizedSize + b;

        return normalizedPrice * maxPrice;
    }
}
