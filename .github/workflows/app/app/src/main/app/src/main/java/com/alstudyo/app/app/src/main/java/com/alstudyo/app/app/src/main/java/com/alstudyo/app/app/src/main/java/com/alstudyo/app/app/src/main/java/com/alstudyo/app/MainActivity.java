package com.alstudyo.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Context;
import android.content.DialogInterface;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.MediaController;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.VideoView;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;

public class MainActivity extends Activity {
    private static final int PICK_VIDEO = 1, PICK_PHOTO = 2, BACKUP = 3, RESTORE = 4;

    private static Bitmap photo;
    private static File result;
    private static volatile boolean busy, newResult;
    private static volatile String message = "1) Videolarinizi ekleyin.";

    private final Handler ui = new Handler(Looper.getMainLooper());
    private Store store;
    private TextView text;
    private Button train;
    private SeekBar strength;
    private ImageView preview;
    private VideoView player;

    private interface Job {
        void run() throws Exception;
    }

    private final Runnable refresh = new Runnable() {
        public void run() {
            text.setText("Klip sayisi: " + store.clips().length + "\n"
                    + TrainService.status + "\n" + message);
            train.setText(TrainService.running ? "Egitimi durdur" : "2) Egitimi baslat");
            preview.setImageBitmap(photo);
            if (newResult && result != null) {
                newResult = false;
                player.setVideoPath(result.getPath());
                player.start();
            }
            ui.postDelayed(this, 500);
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        store = new Store(getFilesDir());
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 9);
        }
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(14);
        root.setPadding(pad, pad, pad, pad);
        root.setBackgroundColor(Color.rgb(18, 18, 22));

        text = new TextView(this);
        text.setTextColor(Color.WHITE);
        text.setTextSize(15);
        root.addView(text);

        add(root, "1) Video ekle (birden fazla secilebilir)", new View.OnClickListener() {
            public void onClick(View v) {
                if (busy) return;
                Intent i = open("video/*");
                i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                startActivityForResult(i, PICK_VIDEO);
            }
        });
        train = add(root, "2) Egitimi baslat", new View.OnClickListener() {
            public void onClick(View v) {
                toggleTraining();
            }
        });
        add(root, "3) Fotograf sec", new View.OnClickListener() {
            public void onClick(View v) {
                if (!busy) startActivityForResult(open("image/*"), PICK_PHOTO);
            }
        });

        TextView label = new TextView(this);
        label.setTextColor(Color.LTGRAY);
        label.setText("Hareket gucu (orta = normal)");
        root.addView(label);
        strength = new SeekBar(this);
        strength.setMax(300);
        strength.setProgress(100);
        root.addView(strength);

        add(root, "4) VIDEO OLUSTUR", new View.OnClickListener() {
            public void onClick(View v) {
                generate();
            }
        });

        preview = new ImageView(this);
        preview.setAdjustViewBounds(true);
        root.addView(preview, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(200)));
        player = new VideoView(this);
        MediaController controls = new MediaController(this);
        controls.setAnchorView(player);
        player.setMediaController(controls);
        root.addView(player, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(320)));

        add(root, "Modeli yedekle", new View.OnClickListener() {
            public void onClick(View v) {
                if (busy || !store.model.exists()) {
                    message = "Henuz yedeklenecek model yok veya islem suruyor.";
                    return;
                }
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("application/octet-stream");
                i.putExtra(Intent.EXTRA_TITLE, "alstudyo_model.bin");
                startActivityForResult(i, BACKUP);
            }
        });
        add(root, "Yedekten model yukle", new View.OnClickListener() {
            public void onClick(View v) {
                if (idle()) startActivityForResult(open("*/*"), RESTORE);
            }
        });
        add(root, "Eklenen videolari sil", new View.OnClickListener() {
            public void onClick(View v) {
                if (idle()) confirm("Tum klipler silinsin mi?", new Runnable() {
                    public void run() {
                        store.deleteClips();
                        message = "Klipler silindi.";
                    }
                });
            }
        });
        add(root, "Modeli sifirla", new View.OnClickListener() {
            public void onClick(View v) {
                if (idle()) confirm("Egitilmis model silinsin mi?", new Runnable() {
                    public void run() {
                        store.model.delete();
                        TrainService.status = "";
                        message = "Model silindi.";
                    }
                });
            }
        });

        ScrollView scroll = new ScrollView(this);
        scroll.addView(root);
        setContentView(scroll);
    }

    @Override
    protected void onResume() {
        super.onResume();
        ui.post(refresh);
    }

    @Override
    protected void onPause() {
        super.onPause();
        ui.removeCallbacks(refresh);
    }

    private boolean idle() {
        if (busy || TrainService.running) {
            message = "Once egitimi / islemi durdurun.";
            return false;
        }
        return true;
    }

    private void confirm(String question, final Runnable yes) {
        new AlertDialog.Builder(this)
                .setMessage(question)
                .setPositiveButton("Evet", new DialogInterface.OnClickListener() {
                    public void onClick(DialogInterface d, int which) {
                        yes.run();
                    }
                })
                .setNegativeButton("Vazgec", null)
                .show();
    }

    private void toggleTraining() {
        if (TrainService.running) {
            TrainService.stop = true;
            message = "Durduruluyor...";
        } else if (store.clips().length == 0) {
            message = "Once video ekleyin.";
        } else {
            message = "Egitim arka planda surer. Telefonu sarjda tutun.";
            startService(new Intent(this, TrainService.class));
        }
    }

    private Intent open(String type) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType(type);
        return i;
    }

    private void background(final Job job) {
        busy = true;
        new Thread(new Runnable() {
            public void run() {
                try {
                    job.run();
                } catch (Throwable e) {
                    message = "Hata: " + e.getMessage() + " (" + e.getClass().getSimpleName() + ")";
                } finally {
                    busy = false;
                }
            }
        }).start();
    }

    @Override
    protected void onActivityResult(final int request, int code, Intent data) {
        super.onActivityResult(request, code, data);
        if (code != RESULT_OK || data == null || busy) return;
        final List<Uri> uris = new ArrayList<Uri>();
        ClipData many = data.getClipData();
        if (many != null) {
            for (int i = 0; i < many.getItemCount(); i++) uris.add(many.getItemAt(i).getUri());
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }
        if (uris.isEmpty()) return;
        final Context app = getApplicationContext();
        final Store s = store;
        message = "Calisiyor...";
        background(new Job() {
            public void run() throws Exception {
                if (request == PICK_VIDEO) {
                    addVideos(app, s, uris);
                } else if (request == PICK_PHOTO) {
                    photo = Media.loadPhoto(app, uris.get(0));
                    message = "Fotograf hazir. 4) VIDEO OLUSTUR'a basin.";
                } else if (request == BACKUP) {
                    OutputStream out = app.getContentResolver().openOutputStream(uris.get(0));
                    if (out == null) throw new IOException("Dosya yazilamadi");
                    synchronized (s) {
                        Media.copy(new FileInputStream(s.model), out);
                    }
                    message = "Model yedeklendi.";
                } else if (request == RESTORE) {
                    restore(app, s, uris.get(0));
                }
            }
        });
    }

    private static void addVideos(Context app, Store s, List<Uri> uris) {
        int added = 0, failed = 0;
        for (int i = 0; i < uris.size(); i++) {
            final String head = "Video " + (i + 1) + "/" + uris.size() + " isleniyor. ";
            try {
                added += Media.addVideo(app, uris.get(i), s, new Media.Progress() {
                    public void report(String t) {
                        message = head + t;
                    }
                });
            } catch (Exception e) {
                failed++;
            }
        }
        message = added + " klip eklendi."
                + (failed > 0 ? " " + failed + " video okunamadi." : "")
                + (added == 0 ? " Kesmesiz ve hareketli video secin." : "");
    }

    private static void restore(Context app, Store s, Uri uri) throws IOException {
        InputStream in = app.getContentResolver().openInputStream(uri);
        if (in == null) throw new IOException("Dosya acilamadi");
        Store check = new Store(new File(app.getCacheDir(), "yedek"));
        Media.copy(in, new FileOutputStream(check.model));
        s.saveNet(check.loadNet());
        check.model.delete();
        message = "Model yedekten yuklendi.";
    }

    private void generate() {
        if (busy) return;
        if (!store.model.exists()) {
            message = "Model yok. Egitimi baslatip en az 2 dakika bekleyin.";
            return;
        }
        if (photo == null) {
            message = "Once fotograf secin.";
            return;
        }
        final Bitmap image = photo;
        final float power = strength.getProgress() / 100f;
        final Context app = getApplicationContext();
        final Store s = store;
        message = "Video olusturuluyor...";
        background(new Job() {
            public void run() throws Exception {
                Net net;
                synchronized (s) {
                    net = s.loadNet();
                }
                File file = new File(app.getCacheDir(),
                        "sonuc_" + System.currentTimeMillis() + ".mp4");
                Media.encode(net, image, power, file, new Media.Progress() {
                    public void report(String t) {
                        message = t;
                    }
                });
                Media.saveToGallery(app, file);
                if (result != null) result.delete();
                result = file;
                newResult = true;
                message = "Hazir! Galeri > Movies/AlStudyo klasorune kaydedildi.";
            }
        });
    }

    private Button add(LinearLayout root, String title, View.OnClickListener listener) {
        Button b = new Button(this);
        b.setText(title);
        b.setAllCaps(false);
        b.setOnClickListener(listener);
        root.addView(b);
        return b;
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
