package com.alstudyo.app;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.media.MediaMuxer;
import android.net.Uri;
import android.provider.MediaStore;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;

/** Video okuma, fotograf okuma, MP4 yazma ve galeriye kaydetme. */
public final class Media {
    static final int FPS = 20, FRAMES = 100; // 5 saniyelik cikti

    public interface Progress {
        void report(String text);
    }

    private static float[] toFloat(Bitmap b) {
        int w = b.getWidth(), h = b.getHeight();
        int[] px = new int[w * h];
        b.getPixels(px, 0, w, 0, 0, w, h);
        float[] p = new float[w * h * 3];
        for (int i = 0; i < px.length; i++) {
            p[i * 3] = ((px[i] >> 16) & 255) / 255f;
            p[i * 3 + 1] = ((px[i] >> 8) & 255) / 255f;
            p[i * 3 + 2] = (px[i] & 255) / 255f;
        }
        return p;
    }

    /** Videoyu 5 saniyelik kliplere boler (video basina en fazla 5 dakika). */
    static int addVideo(Context context, Uri uri, Store store, Progress progress)
            throws Exception {
        MediaMetadataRetriever r = new MediaMetadataRetriever();
        try {
            r.setDataSource(context, uri);
            String d = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            long ms = d == null ? 5000 : Long.parseLong(d);
            if (ms < 500) throw new IOException("Video cok kisa");
            int parts = (int) Math.max(1, Math.min(60, ms / 5000));
            long length = Math.min(5000, ms);
            int added = 0;
            for (int part = 0; part < parts; part++) {
                progress.report("Parca " + (part + 1) + "/" + parts);
                byte[] clip = new byte[Store.FRAMES * Store.BYTES];
                float[] first = null, previous = null;
                double motion = 0;
                boolean cut = false, ok = true;
                for (int k = 0; k < Store.FRAMES; k++) {
                    long us = (part * 5000L + (length - 60) * k / (Store.FRAMES - 1)) * 1000L;
                    Bitmap bmp = r.getFrameAtTime(us, MediaMetadataRetriever.OPTION_CLOSEST);
                    if (bmp == null) {
                        ok = false;
                        break;
                    }
                    Bitmap soft = bmp.copy(Bitmap.Config.ARGB_8888, false);
                    Bitmap mid = Bitmap.createScaledBitmap(soft, 192, 192, true);
                    float[] p = Net.shrink(toFloat(mid), 192, 192);
                    if (first == null) first = p;
                    double fromFirst = 0, fromPrevious = 0;
                    for (int i = 0; i < p.length; i++) {
                        fromFirst += Math.abs(p[i] - first[i]);
                        if (previous != null) fromPrevious += Math.abs(p[i] - previous[i]);
                        clip[k * Store.BYTES + i] = (byte) Math.round(p[i] * 255);
                    }
                    motion = Math.max(motion, fromFirst / p.length);
                    if (fromPrevious / p.length > 0.2) cut = true;
                    previous = p;
                }
                // sahne gecisi olan veya hic hareket olmayan parcalar atlanir
                if (ok && !cut && motion > 0.008) {
                    store.addClip(clip);
                    added++;
                }
            }
            return added;
        } finally {
            r.release();
        }
    }

    /** Fotografi donme bilgisine gore duzeltip en fazla 640 piksele kucultur. */
    static Bitmap loadPhoto(Context context, Uri uri) throws IOException {
        File copy = new File(context.getCacheDir(), "foto.tmp");
        InputStream in = context.getContentResolver().openInputStream(uri);
        if (in == null) throw new IOException("Fotograf acilamadi");
        copy(in, new FileOutputStream(copy));
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(copy.getPath(), o);
        int sample = 1;
        while (Math.max(o.outWidth, o.outHeight) / (sample * 2) >= 640) sample *= 2;
        o = new BitmapFactory.Options();
        o.inSampleSize = sample;
        o.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap bmp = BitmapFactory.decodeFile(copy.getPath(), o);
        if (bmp == null) throw new IOException("Fotograf okunamadi");
        int rot = new ExifInterface(copy.getPath()).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
        Matrix m = new Matrix();
        if (rot == ExifInterface.ORIENTATION_ROTATE_90) m.postRotate(90);
        if (rot == ExifInterface.ORIENTATION_ROTATE_180) m.postRotate(180);
        if (rot == ExifInterface.ORIENTATION_ROTATE_270) m.postRotate(270);
        bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), m, true);
        float s = Math.min(1f, 640f / Math.max(bmp.getWidth(), bmp.getHeight()));
        int w = Math.max(160, Math.round(bmp.getWidth() * s / 16f) * 16);
        int h = Math.max(160, Math.round(bmp.getHeight() * s / 16f) * 16);
        return Bitmap.createScaledBitmap(bmp, w, h, true);
    }

    static void copy(InputStream in, OutputStream out) throws IOException {
        try {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        } finally {
            in.close();
            out.close();
        }
    }

    /** Agin urettigi kareleri H.264 MP4 olarak yazar. */
    static void encode(Net net, Bitmap photo, float strength, File file, Progress progress)
            throws Exception {
        int w = photo.getWidth(), h = photo.getHeight();
        float[] image = toFloat(photo);
        float[] small = Net.shrink(image, w, h);
        Net.Work work = new Net.Work();
        int[] out = new int[w * h];

        MediaFormat f = MediaFormat.createVideoFormat("video/avc", w, h);
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        f.setInteger(MediaFormat.KEY_BIT_RATE, 4000000);
        f.setInteger(MediaFormat.KEY_FRAME_RATE, FPS);
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        MediaCodec codec = MediaCodec.createEncoderByType("video/avc");
        MediaMuxer muxer = null;
        try {
            codec.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            codec.start();
            muxer = new MediaMuxer(file.getPath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
            int track = -1, sent = 0;
            boolean ended = false, done = false;
            long deadline = System.currentTimeMillis() + 120000;
            while (!done) {
                if (System.currentTimeMillis() > deadline) {
                    throw new IOException("Video kodlayici yanit vermiyor");
                }
                if (!ended) {
                    int in = codec.dequeueInputBuffer(10000);
                    if (in >= 0) {
                        if (sent < FRAMES) {
                            net.render(image, w, h, small, sent / (FRAMES - 1f),
                                    strength, work, out);
                            fill(codec.getInputImage(in), out, w, h);
                            codec.queueInputBuffer(in, 0, w * h * 3 / 2,
                                    sent * 1000000L / FPS, 0);
                            sent++;
                            progress.report("Video olusturuluyor: " + sent + "/" + FRAMES);
                            deadline = System.currentTimeMillis() + 120000;
                        } else {
                            codec.queueInputBuffer(in, 0, 0, sent * 1000000L / FPS,
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            ended = true;
                        }
                    }
                }
                int o = codec.dequeueOutputBuffer(info, 10000);
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    track = muxer.addTrack(codec.getOutputFormat());
                    muxer.start();
                } else if (o >= 0) {
                    ByteBuffer data = codec.getOutputBuffer(o);
                    boolean config = (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                    if (!config && info.size > 0 && track >= 0) {
                        data.position(info.offset);
                        data.limit(info.offset + info.size);
                        muxer.writeSampleData(track, data, info);
                    }
                    done = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    codec.releaseOutputBuffer(o, false);
                }
            }
            muxer.stop();
        } finally {
            codec.release();
            if (muxer != null) muxer.release();
        }
    }

    /** RGB kareyi kodlayicinin YUV duzlemlerine yazar. */
    private static void fill(Image img, int[] argb, int w, int h) {
        Image.Plane[] p = img.getPlanes();
        ByteBuffer yb = p[0].getBuffer(), ub = p[1].getBuffer(), vb = p[2].getBuffer();
        int yr = p[0].getRowStride(), ys = p[0].getPixelStride();
        int ur = p[1].getRowStride(), us = p[1].getPixelStride();
        int vr = p[2].getRowStride(), vs = p[2].getPixelStride();
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int c = argb[y * w + x];
                int r = (c >> 16) & 255, g = (c >> 8) & 255, b = c & 255;
                yb.put(y * yr + x * ys, (byte) (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16));
                if ((x & 1) == 0 && (y & 1) == 0) {
                    int u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                    int v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                    ub.put((y / 2) * ur + (x / 2) * us, (byte) u);
                    vb.put((y / 2) * vr + (x / 2) * vs, (byte) v);
                }
            }
        }
    }

    /** MP4 dosyasini Galeri'de Movies/AlStudyo klasorune kopyalar. */
    static void saveToGallery(Context context, File file) throws IOException {
        ContentResolver cr = context.getContentResolver();
        ContentValues v = new ContentValues();
        v.put("_display_name", "alstudyo_" + System.currentTimeMillis() + ".mp4");
        v.put("mime_type", "video/mp4");
        v.put("relative_path", "Movies/AlStudyo");
        v.put("is_pending", 1);
        Uri uri = cr.insert(MediaStore.Video.Media.getContentUri("external_primary"), v);
        if (uri == null) throw new IOException("Galeriye eklenemedi");
        OutputStream out = cr.openOutputStream(uri);
        if (out == null) throw new IOException("Galeriye yazilamadi");
        copy(new FileInputStream(file), out);
        ContentValues ready = new ContentValues();
        ready.put("is_pending", 0);
        cr.update(uri, ready, null, null);
    }
}
