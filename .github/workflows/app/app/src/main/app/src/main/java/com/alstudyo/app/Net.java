package com.alstudyo.app;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

/**
 * Sifirdan yazilmis evrisimli sinir agi (CNN).
 * Girdi: bir resim + zaman. Cikti: o resmin her noktasinin nasil hareket edecegi.
 */
public final class Net {
    public static final int S = 64;                 // agin gordugu resim boyutu
    static final int G = 32;                        // hareket alani boyutu
    private static final float SCALE = 0.15f, SMOOTH = 0.02f;
    private static final int L = 7;
    private static final int[] CIN = {9, 24, 32, 48, 80, 56, 24};
    private static final int[] COUT = {24, 32, 48, 48, 32, 24, 2};
    private static final int[] STRIDE = {2, 2, 2, 1, 1, 1, 1};
    private static final int[] NIN = {64, 32, 16, 8, 16, 32, 32};
    private static final int[] NOUT = {32, 16, 8, 8, 16, 32, 32};

    private final float[][] w = new float[L][], b = new float[L][];
    private final float[][] mw = new float[L][], vw = new float[L][];
    private final float[][] mb = new float[L][], vb = new float[L][];
    public long step;

    public Net(long seed) {
        Random r = new Random(seed);
        for (int l = 0; l < L; l++) {
            w[l] = new float[CIN[l] * COUT[l] * 9];
            b[l] = new float[COUT[l]];
            float std = (float) Math.sqrt(2.0 / (CIN[l] * 9));
            if (l == L - 1) std = 0.005f;
            for (int i = 0; i < w[l].length; i++) w[l][i] = (float) r.nextGaussian() * std;
            mw[l] = new float[w[l].length];
            vw[l] = new float[w[l].length];
            mb[l] = new float[b[l].length];
            vb[l] = new float[b[l].length];
        }
    }

    public int weightCount() {
        int n = 0;
        for (int l = 0; l < L; l++) n += w[l].length + b[l].length;
        return n;
    }

    /** Bir egitim ornegi: ilk kare, hedef kare ve hedefin zamani (0..1). */
    public static final class Sample {
        final float[] first, target;
        final float t;

        public Sample(float[] first, float[] target, float t) {
            this.first = first;
            this.target = target;
            this.t = t;
        }
    }

    /** Bir is parcaciginin calisma alani. */
    public static final class Work {
        final float[][] x = new float[L][], y = new float[L][];
        final float[][] dy = new float[L][], dcat = new float[L][];
        final float[][] gw = new float[L][], gb = new float[L][];
        float error;

        public Work() {
            for (int l = 0; l < L; l++) {
                y[l] = new float[COUT[l] * (NOUT[l] + 2) * (NOUT[l] + 2)];
                dy[l] = new float[y[l].length];
                gw[l] = new float[CIN[l] * COUT[l] * 9];
                gb[l] = new float[COUT[l]];
            }
            for (int l : new int[]{0, 4, 5}) x[l] = new float[CIN[l] * (NIN[l] + 2) * (NIN[l] + 2)];
            x[1] = y[0];
            x[2] = y[1];
            x[3] = y[2];
            x[6] = y[5];
            dcat[4] = new float[x[4].length];
            dcat[5] = new float[x[5].length];
        }
    }

    // ---------------------------------------------------------------- evrisim

    private void conv(int l, float[] in, float[] out) {
        int iw = NIN[l] + 2, n = NOUT[l], ow = n + 2, s = STRIDE[l];
        float[] wl = w[l];
        for (int o = 0; o < COUT[l]; o++) {
            int oOff = o * ow * ow;
            for (int y = 0; y < n; y++) {
                int po = oOff + (y + 1) * ow + 1;
                Arrays.fill(out, po, po + n, b[l][o]);
            }
            for (int i = 0; i < CIN[l]; i++) {
                int k = (o * CIN[l] + i) * 9;
                float w0 = wl[k], w1 = wl[k + 1], w2 = wl[k + 2], w3 = wl[k + 3], w4 = wl[k + 4];
                float w5 = wl[k + 5], w6 = wl[k + 6], w7 = wl[k + 7], w8 = wl[k + 8];
                int iOff = i * iw * iw;
                for (int y = 0; y < n; y++) {
                    int po = oOff + (y + 1) * ow + 1;
                    int p0 = iOff + y * s * iw, p1 = p0 + iw, p2 = p1 + iw;
                    for (int x = 0; x < n; x++) {
                        int q = x * s;
                        out[po + x] += w0 * in[p0 + q] + w1 * in[p0 + q + 1] + w2 * in[p0 + q + 2]
                                + w3 * in[p1 + q] + w4 * in[p1 + q + 1] + w5 * in[p1 + q + 2]
                                + w6 * in[p2 + q] + w7 * in[p2 + q + 1] + w8 * in[p2 + q + 2];
                    }
                }
            }
            if (l < L - 1) {
                for (int y = 0; y < n; y++) {
                    int po = oOff + (y + 1) * ow + 1;
                    for (int x = 0; x < n; x++) if (out[po + x] < 0) out[po + x] *= 0.1f;
                }
            }
        }
    }

    private void convBack(int l, float[] in, float[] dOut, float[] dIn, float[] gw, float[] gb) {
        int iw = NIN[l] + 2, n = NOUT[l], ow = n + 2, s = STRIDE[l];
        float[] wl = w[l];
        for (int o = 0; o < COUT[l]; o++) {
            int oOff = o * ow * ow;
            float sum = 0;
            for (int y = 0; y < n; y++) {
                int po = oOff + (y + 1) * ow + 1;
                for (int x = 0; x < n; x++) sum += dOut[po + x];
            }
            gb[o] += sum;
            for (int i = 0; i < CIN[l]; i++) {
                int k = (o * CIN[l] + i) * 9;
                float w0 = wl[k], w1 = wl[k + 1], w2 = wl[k + 2], w3 = wl[k + 3], w4 = wl[k + 4];
                float w5 = wl[k + 5], w6 = wl[k + 6], w7 = wl[k + 7], w8 = wl[k + 8];
                float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
                int iOff = i * iw * iw;
                for (int y = 0; y < n; y++) {
                    int po = oOff + (y + 1) * ow + 1;
                    int p0 = iOff + y * s * iw, p1 = p0 + iw, p2 = p1 + iw;
                    for (int x = 0; x < n; x++) {
                        int q = x * s;
                        float d = dOut[po + x];
                        g0 += d * in[p0 + q];
                        g1 += d * in[p0 + q + 1];
                        g2 += d * in[p0 + q + 2];
                        g3 += d * in[p1 + q];
                        g4 += d * in[p1 + q + 1];
                        g5 += d * in[p1 + q + 2];
                        g6 += d * in[p2 + q];
                        g7 += d * in[p2 + q + 1];
                        g8 += d * in[p2 + q + 2];
                        if (dIn != null) {
                            dIn[p0 + q] += w0 * d;
                            dIn[p0 + q + 1] += w1 * d;
                            dIn[p0 + q + 2] += w2 * d;
                            dIn[p1 + q] += w3 * d;
                            dIn[p1 + q + 1] += w4 * d;
                            dIn[p1 + q + 2] += w5 * d;
                            dIn[p2 + q] += w6 * d;
                            dIn[p2 + q + 1] += w7 * d;
                            dIn[p2 + q + 2] += w8 * d;
                        }
                    }
                }
                gw[k] += g0;
                gw[k + 1] += g1;
                gw[k + 2] += g2;
                gw[k + 3] += g3;
                gw[k + 4] += g4;
                gw[k + 5] += g5;
                gw[k + 6] += g6;
                gw[k + 7] += g7;
                gw[k + 8] += g8;
            }
        }
    }

    /** Dusuk cozunurlugu 2 kat buyutup atlama baglantisiyla birlestirir. */
    private static void join(float[] low, int lowC, float[] skip, int n, float[] out) {
        int ow = n + 2, lw = n / 2 + 2;
        for (int c = 0; c < lowC; c++) {
            for (int y = 0; y < n; y++) {
                for (int x = 0; x < n; x++) {
                    out[c * ow * ow + (y + 1) * ow + x + 1] =
                            low[c * lw * lw + (y / 2 + 1) * lw + x / 2 + 1];
                }
            }
        }
        System.arraycopy(skip, 0, out, lowC * ow * ow, skip.length);
    }

    private static void split(float[] d, int lowC, float[] dLow, float[] dSkip, int n) {
        int ow = n + 2, lw = n / 2 + 2;
        for (int c = 0; c < lowC; c++) {
            for (int y = 0; y < n; y++) {
                for (int x = 0; x < n; x++) {
                    dLow[c * lw * lw + (y / 2 + 1) * lw + x / 2 + 1] +=
                            d[c * ow * ow + (y + 1) * ow + x + 1];
                }
            }
        }
        int off = lowC * ow * ow;
        for (int i = 0; i < dSkip.length; i++) dSkip[i] += d[off + i];
    }

    /** Agi calistirir. Sonuc: work.y[6] icinde 2 kanalli 32x32 hareket alani. */
    void forward(float[] image, float t, Work k) {
        float[] in = k.x[0];
        int iw = S + 2, area = iw * iw;
        float[] time = {t, (float) Math.sin(Math.PI * t), (float) Math.sin(2 * Math.PI * t),
                (float) Math.sin(4 * Math.PI * t)};
        for (int y = 0; y < S; y++) {
            for (int x = 0; x < S; x++) {
                int p = (y + 1) * iw + x + 1;
                for (int c = 0; c < 3; c++) in[c * area + p] = image[(y * S + x) * 3 + c] - 0.5f;
                in[3 * area + p] = 2f * x / (S - 1) - 1;
                in[4 * area + p] = 2f * y / (S - 1) - 1;
                for (int c = 0; c < 4; c++) in[(5 + c) * area + p] = time[c];
            }
        }
        conv(0, k.x[0], k.y[0]);
        conv(1, k.x[1], k.y[1]);
        conv(2, k.x[2], k.y[2]);
        conv(3, k.x[3] = k.y[2], k.y[3]);
        join(k.y[3], 48, k.y[1], 16, k.x[4]);
        conv(4, k.x[4], k.y[4]);
        join(k.y[4], 32, k.y[0], 32, k.x[5]);
        conv(5, k.x[5], k.y[5]);
        conv(6, k.x[6], k.y[6]);
    }

    // ---------------------------------------------------------------- resim islemleri

    /** Iki dogrusal ornekleme. out: r,g,b, d/dx (3), d/dy (3). x,y: 0..1 */
    public static void sample(float[] p, int w, int h, float x, float y, float[] out) {
        float px = x * (w - 1), py = y * (h - 1);
        boolean inX = px > 0 && px < w - 1, inY = py > 0 && py < h - 1;
        px = Math.max(0, Math.min(w - 1.001f, px));
        py = Math.max(0, Math.min(h - 1.001f, py));
        int x0 = (int) px, y0 = (int) py;
        float fx = px - x0, fy = py - y0;
        int i = (y0 * w + x0) * 3, j = i + w * 3;
        for (int c = 0; c < 3; c++) {
            float a = p[i + c], bb = p[i + 3 + c], d = p[j + c], e = p[j + 3 + c];
            float top = a + (bb - a) * fx, bot = d + (e - d) * fx;
            out[c] = top + (bot - top) * fy;
            out[3 + c] = inX ? ((bb - a) * (1 - fy) + (e - d) * fy) * (w - 1) : 0;
            out[6 + c] = inY ? (bot - top) * (h - 1) : 0;
        }
    }

    private static float[] blur(float[] p) {
        float[] a = new float[p.length], o = new float[p.length];
        for (int pass = 0; pass < 2; pass++) {
            float[] src = pass == 0 ? p : a, dst = pass == 0 ? a : o;
            for (int y = 0; y < S; y++) {
                for (int x = 0; x < S; x++) {
                    for (int c = 0; c < 3; c++) {
                        float s = 0;
                        for (int d = -3; d <= 3; d++) {
                            int q = Math.max(0, Math.min(S - 1, (pass == 0 ? x : y) + d));
                            s += src[(pass == 0 ? y * S + q : q * S + x) * 3 + c];
                        }
                        dst[(y * S + x) * 3 + c] = s / 7;
                    }
                }
            }
        }
        return o;
    }

    // ---------------------------------------------------------------- kayip ve geri yayilim

    void backward(Sample sm, Work k) {
        forward(sm.first, sm.t, k);
        for (int l = 0; l < L; l++) Arrays.fill(k.dy[l], 0);
        Arrays.fill(k.dcat[4], 0);
        Arrays.fill(k.dcat[5], 0);
        float[] flow = k.y[6], dFlow = k.dy[6];
        int gw = G + 2, area = gw * gw;
        float[][] src = {sm.first, blur(sm.first)};
        float[][] dst = {sm.target, blur(sm.target)};
        float[] s = new float[9];
        float total = 0, norm = 1f / (S * S * 3);
        for (int y = 0; y < S; y++) {
            float gy = y * (G - 1f) / (S - 1);
            int y0 = Math.min(G - 2, (int) gy);
            float fy = gy - y0;
            for (int x = 0; x < S; x++) {
                float gx = x * (G - 1f) / (S - 1);
                int x0 = Math.min(G - 2, (int) gx);
                float fx = gx - x0;
                int a = (y0 + 1) * gw + x0 + 1;
                int[] at = {a, a + 1, a + gw, a + gw + 1};
                float[] wt = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
                float u = 0, v = 0;
                for (int n = 0; n < 4; n++) {
                    u += wt[n] * flow[at[n]];
                    v += wt[n] * flow[area + at[n]];
                }
                float nx = x / (S - 1f) + u * SCALE, ny = y / (S - 1f) + v * SCALE;
                float du = 0, dv = 0;
                for (int scale = 0; scale < 2; scale++) {
                    sample(src[scale], S, S, nx, ny, s);
                    for (int c = 0; c < 3; c++) {
                        float d = s[c] - dst[scale][(y * S + x) * 3 + c];
                        float q = (float) Math.sqrt(d * d + 0.0004f);
                        if (scale == 0) total += Math.abs(d);
                        du += d / q * s[3 + c];
                        dv += d / q * s[6 + c];
                    }
                }
                du *= SCALE * norm;
                dv *= SCALE * norm;
                for (int n = 0; n < 4; n++) {
                    dFlow[at[n]] += wt[n] * du;
                    dFlow[area + at[n]] += wt[n] * dv;
                }
            }
        }
        k.error += total * norm;
        // puruzsuzluk: komsu noktalar benzer hareket etsin
        float lambda = SMOOTH / (G * G);
        for (int c = 0; c < 2; c++) {
            for (int y = 0; y < G; y++) {
                for (int x = 0; x < G; x++) {
                    int p = c * area + (y + 1) * gw + x + 1;
                    for (int n = 0; n < 2; n++) {
                        if (n == 0 ? x == G - 1 : y == G - 1) continue;
                        int q = p + (n == 0 ? 1 : gw);
                        float d = (flow[q] - flow[p]) * G;
                        float g = lambda * G * d / (float) Math.sqrt(d * d + 0.01f);
                        dFlow[q] += g;
                        dFlow[p] -= g;
                    }
                }
            }
        }

        convBack(6, k.x[6], k.dy[6], k.dy[5], k.gw[6], k.gb[6]);
        activation(k.y[5], k.dy[5]);
        convBack(5, k.x[5], k.dy[5], k.dcat[5], k.gw[5], k.gb[5]);
        split(k.dcat[5], 32, k.dy[4], k.dy[0], 32);
        activation(k.y[4], k.dy[4]);
        convBack(4, k.x[4], k.dy[4], k.dcat[4], k.gw[4], k.gb[4]);
        split(k.dcat[4], 48, k.dy[3], k.dy[1], 16);
        activation(k.y[3], k.dy[3]);
        convBack(3, k.x[3], k.dy[3], k.dy[2], k.gw[3], k.gb[3]);
        activation(k.y[2], k.dy[2]);
        convBack(2, k.x[2], k.dy[2], k.dy[1], k.gw[2], k.gb[2]);
        activation(k.y[1], k.dy[1]);
        convBack(1, k.x[1], k.dy[1], k.dy[0], k.gw[1], k.gb[1]);
        activation(k.y[0], k.dy[0]);
        convBack(0, k.x[0], k.dy[0], null, k.gw[0], k.gb[0]);
    }

    private static void activation(float[] y, float[] dy) {
        for (int i = 0; i < y.length; i++) if (y[i] < 0) dy[i] *= 0.1f;
    }

    /** Bir egitim adimi. Ortalama resim hatasini dondurur. */
    public float train(final List<Sample> batch, final Work[] work, ExecutorService pool, float lr)
            throws Exception {
        List<Callable<Void>> jobs = new ArrayList<Callable<Void>>();
        for (int i = 0; i < work.length; i++) {
            final int id = i;
            jobs.add(new Callable<Void>() {
                public Void call() {
                    Work k = work[id];
                    k.error = 0;
                    for (int l = 0; l < L; l++) {
                        Arrays.fill(k.gw[l], 0);
                        Arrays.fill(k.gb[l], 0);
                    }
                    for (int s = id; s < batch.size(); s += work.length) {
                        backward(batch.get(s), k);
                    }
                    return null;
                }
            });
        }
        for (Future<Void> f : pool.invokeAll(jobs)) f.get();
        float error = 0;
        for (Work k : work) error += k.error;
        error /= batch.size();
        if (Float.isNaN(error)) throw new ArithmeticException("Egitim bozuldu (NaN)");
        step++;
        float c1 = (float) (1 - Math.pow(0.9, step)), c2 = (float) (1 - Math.pow(0.99, step));
        float rate = lr * Math.min(1f, step / 100f);
        for (int l = 0; l < L; l++) {
            update(w[l], mw[l], vw[l], work, l, true, batch.size(), rate, c1, c2);
            update(b[l], mb[l], vb[l], work, l, false, batch.size(), rate, c1, c2);
        }
        return error;
    }

    private static void update(float[] p, float[] m, float[] v, Work[] work, int l, boolean weight,
                               int count, float lr, float c1, float c2) {
        for (int i = 0; i < p.length; i++) {
            float g = 0;
            for (Work k : work) g += weight ? k.gw[l][i] : k.gb[l][i];
            g /= count;
            m[i] = 0.9f * m[i] + 0.1f * g;
            v[i] = 0.99f * v[i] + 0.01f * g * g;
            p[i] -= lr * (m[i] / c1) / ((float) Math.sqrt(v[i] / c2) + 1e-8f);
        }
    }

    // ---------------------------------------------------------------- video uretme

    /** Verilen resim ve zaman icin 32x32 hareket alani (u,v ardisik). */
    float[] motion(float[] image64, float t, Work k) {
        forward(image64, t, k);
        int gw = G + 2;
        float[] out = new float[G * G * 2];
        for (int y = 0; y < G; y++) {
            for (int x = 0; x < G; x++) {
                int p = (y + 1) * gw + x + 1;
                out[(y * G + x) * 2] = k.y[6][p] * SCALE;
                out[(y * G + x) * 2 + 1] = k.y[6][gw * gw + p] * SCALE;
            }
        }
        return out;
    }

    /** Buyuk resmi agin gordugu 64x64 boyuta ortalayarak kucultur. */
    public static float[] shrink(float[] p, int w, int h) {
        float[] out = new float[S * S * 3];
        for (int y = 0; y < S; y++) {
            int ya = y * h / S, yb = Math.max(ya + 1, (y + 1) * h / S);
            for (int x = 0; x < S; x++) {
                int xa = x * w / S, xb = Math.max(xa + 1, (x + 1) * w / S);
                for (int c = 0; c < 3; c++) {
                    float s = 0;
                    for (int yy = ya; yy < yb; yy++) {
                        for (int xx = xa; xx < xb; xx++) s += p[(yy * w + xx) * 3 + c];
                    }
                    out[(y * S + x) * 3 + c] = s / ((yb - ya) * (xb - xa));
                }
            }
        }
        return out;
    }

    /** Resmi t anindaki haline getirir. small = shrink(image). */
    public void render(float[] image, int iw, int ih, float[] small, float t, float strength,
                       Work k, int[] argb) {
        float[] zero = motion(small, 0, k), now = motion(small, t, k);
        for (int i = 0; i < now.length; i++) now[i] = (now[i] - zero[i]) * strength;
        float[] s = new float[9];
        for (int y = 0; y < ih; y++) {
            float ny = y / (ih - 1f), gy = ny * (G - 1);
            int y0 = Math.min(G - 2, (int) gy);
            float fy = gy - y0;
            for (int x = 0; x < iw; x++) {
                float nx = x / (iw - 1f), gx = nx * (G - 1);
                int x0 = Math.min(G - 2, (int) gx);
                float fx = gx - x0;
                int a = (y0 * G + x0) * 2, c = a + G * 2;
                float u = (now[a] * (1 - fx) + now[a + 2] * fx) * (1 - fy)
                        + (now[c] * (1 - fx) + now[c + 2] * fx) * fy;
                float v = (now[a + 1] * (1 - fx) + now[a + 3] * fx) * (1 - fy)
                        + (now[c + 1] * (1 - fx) + now[c + 3] * fx) * fy;
                sample(image, iw, ih, nx + u, ny + v, s);
                argb[y * iw + x] = 0xff000000 | (Math.round(s[0] * 255) << 16)
                        | (Math.round(s[1] * 255) << 8) | Math.round(s[2] * 255);
            }
        }
    }

    // ---------------------------------------------------------------- kaydet / yukle

    public void save(DataOutputStream o) throws IOException {
        o.writeInt(0x414C5331);
        o.writeLong(step);
        for (int l = 0; l < L; l++) {
            for (float[] a : new float[][]{w[l], mw[l], vw[l], b[l], mb[l], vb[l]}) {
                for (float f : a) o.writeFloat(f);
            }
        }
    }

    public static Net load(DataInputStream in) throws IOException {
        if (in.readInt() != 0x414C5331) throw new IOException("Gecersiz model dosyasi");
        Net n = new Net(1);
        n.step = in.readLong();
        for (int l = 0; l < L; l++) {
            for (float[] a : new float[][]{n.w[l], n.mw[l], n.vw[l], n.b[l], n.mb[l], n.vb[l]}) {
                for (int i = 0; i < a.length; i++) a[i] = in.readFloat();
            }
        }
        return n;
    }

    /** Yalnizca test icin: agirliga erisim. */
    float[] weights(int l) {
        return w[l];
    }
}
