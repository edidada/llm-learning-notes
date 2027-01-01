package io.github.edidada.llm.vector;

/** Vector similarity helpers. */
public final class VectorMath {

    private VectorMath() {}

    public static double dot(float[] a, float[] b) {
        requireSameLength(a, b);
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return sum;
    }

    public static double norm(float[] a) {
        return Math.sqrt(dot(a, a));
    }

    public static double cosine(float[] a, float[] b) {
        requireSameLength(a, b);
        double denom = norm(a) * norm(b);
        if (denom == 0.0) {
            return 0.0;
        }
        return dot(a, b) / denom;
    }

    private static void requireSameLength(float[] a, float[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException("dimension mismatch: " + a.length + " vs " + b.length);
        }
    }
}
