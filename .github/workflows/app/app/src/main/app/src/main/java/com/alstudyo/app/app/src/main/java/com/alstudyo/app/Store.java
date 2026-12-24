package com.alstudyo.app;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Video parcalarinin (klip) saklanmasi ve egitim dongusu. */
public final class Store {
    public static final int FRAMES = 24;                          // klip basina kare
    static final int BYTES = Net.S * Net.S * 3;                   // kare basina bayt

    private final File dir;
    public final File model;

    public Store(File root) {
        dir = new File(root, "klipler");
        dir.mkdirs();
        model = new File(root, "model.bin");
    }

    public File[] clips() {
        File[] f = dir.listFiles(new java.io.FilenameFilter() {
            public boolean accept(File d, String name) {
                return name.endsWith(".klip");
            }
        });
        return f == null ? new File[0] : f;
    }

    public synchronized void addClip(byte[] data) throws IOException {
        if (data.length != FRAMES * BYTES) throw new IOException("Klip boyutu yanlis");
        File tmp = new File(dir, "yeni.tmp");
        FileOutputStream o = new FileOutputStream(tmp);
        try {
            o.write(data);
        } finally {
            o.close();
        }
        File target = new File(dir, System.currentTimeMillis() + "_" + System.nanoTime() + ".klip");
        if (!tmp.renameTo(target)) throw new IOException("Klip kaydedilemedi");
    }

    public void deleteClips() {
        for (File f : clips()) f.delete();
    }

    static float[] frame(File clip, int k) throws IOException {
        byte[] b = new byte[BYTES];
        RandomAccessFile f = new RandomAccessFile(clip, "r");
        try {
            f.seek((long) k * BYTES);
            f.readFully(b);
        } finally {
            f.close();
        }
        float[] p = new float[BYTES];
        for (int i = 0; i < BYTES; i++) p[i] = (b[i] & 255) / 255f;
        return p;
    }

    /** Veri cogaltma: rastgele kirpma ve isik degisimi (iki kareye ayni). */
    private static float[] augment(float[] p, float zoom, float ox, float oy,
                                   float contrast, float light) {
        float[] out = new float[p.length], s = new float[9];
        int n = Net.S;
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                Net.sample(p, n, n, ox + zoom * x / (n - 1f), oy + zoom * y / (n - 1f), s);
                for (int c = 0; c < 3; c++) {
                    float v = (s[c] - 0.5f) * contrast + 0.5f + light;
                    out[(y * n + x) * 3 + c] = Math.max(0, Math.min(1, v));
                }
            }
        }
        return out;
    }

    static Net.Sample sample(File clip, Random r) throws IOException {
        int k = 1 + r.nextInt(FRAMES - 1);
        float zoom = 0.85f + 0.15f * r.nextFloat();
        float ox = (1 - zoom) * r.nextFloat(), oy = (1 - zoom) * r.nextFloat();
        float contrast = 0.85f + 0.3f * r.nextFloat(), light = (r.nextFloat() - 0.5f) * 0.15f;
        return new Net.Sample(augment(frame(clip, 0), zoom, ox, oy, contrast, light),
                augment(frame(clip, k), zoom, ox, oy, contrast, light), k / (FRAMES - 1f));
    }

    public Net loadNet() throws IOException {
        DataInputStream in = new DataInputStream(
                new BufferedInputStream(new FileInputStream(model), 1 << 16));
        try {
            return Net.load(in);
        } finally {
            in.close();
        }
    }

    public synchronized void saveNet(Net net) throws IOException {
        File tmp = new File(model.getPath() + ".tmp");
        DataOutputStream o = new DataOutputStream(
                new BufferedOutputStream(new FileOutputStream(tmp), 1 << 16));
        try {
            net.save(o);
        } finally {
            o.close();
        }
        if (!tmp.renameTo(model)) throw new IOException("Model kaydedilemedi");
    }

    /** Videolardaki degisimin yuzde kacini tahmin edebiliyor (12 klip uzerinde). */
    public int score(Net net, Net.Work work) throws IOException {
        File[] all = clips();
        if (all.length == 0) return 0;
        Random r = new Random(7);
        double still = 0, made = 0;
        int[] argb = new int[Net.S * Net.S];
        for (int i = 0; i < Math.min(12, all.length); i++) {
            File clip = all[r.nextInt(all.length)];
            float[] first = frame(clip, 0);
            for (int k : new int[]{8, 16, FRAMES - 1}) {
                float[] real = frame(clip, k);
                net.render(first, Net.S, Net.S, first, k / (FRAMES - 1f), 1f, work, argb);
                for (int p = 0; p < argb.length; p++) {
                    for (int c = 0; c < 3; c++) {
                        float v = ((argb[p] >> (16 - 8 * c)) & 255) / 255f;
                        made += Math.abs(v - real[p * 3 + c]);
                        still += Math.abs(first[p * 3 + c] - real[p * 3 + c]);
                    }
                }
            }
        }
        if (still < 1e-6) return 0;
        return (int) Math.round(100 * (1 - made / still));
    }

    public interface Listener {
        boolean report(String status);
    }

    /** Sen durdurana kadar egitir. Dakikada bir kaydeder. */
    public void train(int threads, Listener listener) throws Exception {
        Net net = model.exists() ? loadNet() : new Net(System.nanoTime());
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            Net.Work[] work = new Net.Work[threads];
            for (int i = 0; i < threads; i++) work[i] = new Net.Work();
            Random r = new Random();
            long start = System.currentTimeMillis(), lastSave = start, lastScore = start;
            float error = -1;
            int score = Integer.MIN_VALUE;
            boolean go = true;
            while (go) {
                File[] all = clips();
                if (all.length == 0) throw new IOException("Once video ekleyin");
                for (int round = 0; round < 20 && go; round++) {
                    List<Net.Sample> batch = new ArrayList<Net.Sample>();
                    for (int i = 0; i < 8; i++) {
                        batch.add(sample(all[r.nextInt(all.length)], r));
                    }
                    float lr = net.step < 20000 ? 0.001f : 0.0005f;
                    float e = net.train(batch, work, pool, lr);
                    error = error < 0 ? e : error * 0.98f + e * 0.02f;
                    long now = System.currentTimeMillis();
                    if (now - lastScore > 300000) {
                        score = score(net, work[0]);
                        lastScore = now;
                    }
                    long min = (now - start) / 60000;
                    go = listener.report(String.format(Locale.US,
                            "Adim: %d   Hata: %.4f\nSure: %d sa %d dk   Klip: %d%s",
                            net.step, error, min / 60, min % 60, all.length,
                            score == Integer.MIN_VALUE ? ""
                                    : "\nOgrenilen hareket: %" + score));
                    if (now - lastSave > 60000) {
                        saveNet(net);
                        lastSave = now;
                    }
                }
            }
            saveNet(net);
        } finally {
            pool.shutdown();
        }
    }
}
