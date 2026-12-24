package com.alstudyo.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.os.IBinder;
import android.os.PowerManager;

/** Ekran kapaliyken de egitimi surduren on plan servisi. */
public class TrainService extends Service {
    static volatile boolean running, stop;
    static volatile String status = "";
    private long lastNotice;

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private Notification notice(String text) {
        PendingIntent open = PendingIntent.getActivity(this, 0,
                new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, "egitim")
                .setContentTitle("AlStudyo egitiliyor")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_popup_sync)
                .setContentIntent(open)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .build();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        final NotificationManager manager =
                (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        manager.createNotificationChannel(new NotificationChannel(
                "egitim", "Egitim", NotificationManager.IMPORTANCE_LOW));
        try {
            startForeground(1, notice("Basliyor..."));
        } catch (RuntimeException e) {
            status = "Arka plan egitimi baslatilamadi: " + e.getMessage();
            stopSelf();
            return START_NOT_STICKY;
        }
        if (running) return START_STICKY;
        running = true;
        stop = false;
        status = "Egitim basliyor...";
        PowerManager power = (PowerManager) getSystemService(Context.POWER_SERVICE);
        final PowerManager.WakeLock wake =
                power.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "alstudyo:egitim");
        wake.acquire();
        new Thread(new Runnable() {
            public void run() {
                try {
                    int threads = Math.max(1, Math.min(4,
                            Runtime.getRuntime().availableProcessors() - 1));
                    new Store(getFilesDir()).train(threads, new Store.Listener() {
                        public boolean report(String text) {
                            status = text;
                            long now = System.currentTimeMillis();
                            if (now - lastNotice > 5000) {
                                lastNotice = now;
                                manager.notify(1, notice(text.split("\n")[0]));
                            }
                            return !stop;
                        }
                    });
                    status = "Egitim durdu, model kaydedildi.\n" + status;
                } catch (Throwable e) {
                    status = "Egitim hatasi: " + e.getMessage();
                } finally {
                    running = false;
                    wake.release();
                    stopForeground(true);
                    stopSelf();
                }
            }
        }).start();
        return START_STICKY;
    }
}
