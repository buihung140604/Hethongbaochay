// =====================================================================
//  ESP32 - Hệ thống đo và cảnh báo cháy 2 tầng
//
//  Tầng 1 (liên tục): DHT22 + MQ-2 (+ cảm biến lửa tùy chọn) phát hiện
//                     "nghi ngờ" theo ngưỡng và tốc độ tăng nhiệt.
//  Tầng 2 (xác minh): AI phân loại ảnh (Edge Impulse) chạy trên ESP32.
//                     Người dùng chụp ảnh khu vực đặt cảm biến qua web.
//
//  Kết hợp:
//    - Cảm biến nghi ngờ + ảnh dương tính  -> CHÁY
//    - Cảm biến nghi ngờ + ảnh âm tính     -> AN TOÀN (loại báo giả)
//    - Cảm biến nghi ngờ + chưa có ảnh     -> NGHI NGỜ (chờ xác minh)
//    - Cảm biến vượt ngưỡng nguy hiểm      -> CHÁY (AI không được phủ quyết)
//    - Cảm biến bình thường + ảnh dương tính -> NGHI NGỜ (chế độ kiểm thử)
// =====================================================================
// ---------------------------------------------------------------------
//  CÔNG TẮC GIAI ĐOẠN
//   USE_SENSORS 0 : PHẦN 1 - chỉ ESP32 trung tâm + AI ảnh (tải ảnh qua web)
//   USE_SENSORS 1 : PHẦN 2 - thêm DHT22 + MQ-2, kết hợp 2 tầng
// ---------------------------------------------------------------------
#define USE_SENSORS 0

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#if USE_SENSORS
#include <DHT.h>
#endif
#include <TJpg_Decoder.h>
#include <strings.h>

// >>> Đổi dòng này theo tên project Edge Impulse sau khi train lại <<<
#include <fire-smoke-esp32_inferencing.h>
#include "edge-impulse-sdk/dsp/image/image.hpp"
#include "edge-impulse-sdk/porting/ei_classifier_porting.h"

// ===================== CẤU HÌNH CHÂN =====================
#define PIN_BUZZER 26   // còi chủ động (đã có trên PCB)
#define PIN_DHT    27   // DHT22 (dây DATA)
#define PIN_MQ     34   // MQ-2 AO qua cầu chia áp (ADC1, chỉ nhập)
#define PIN_FLAME  25   // cảm biến lửa IR (DO) - tùy chọn

#define USE_FLAME_SENSOR   0     // đặt 1 nếu có nối cảm biến lửa
#define FLAME_ACTIVE_LEVEL LOW   // phần lớn module báo lửa ở mức LOW

// Nếu khi build báo "multiple definition of ei_malloc" thì đặt về 0
#define OVERRIDE_EI_MALLOC 1

// ===================== NGƯỠNG (CẦN HIỆU CHỈNH) =====================
// Các giá trị dưới đây chỉ là điểm xuất phát. Hãy chỉnh theo dữ liệu
// log thực tế (xem log CSV trên Serial Monitor).
static const uint32_t MQ_WARMUP_MS      = 60000;  // thời gian làm nóng MQ-2
static const int      MQ_DELTA_SUSPECT  = 250;    // mức tăng ADC (0-4095) so với nền -> nghi ngờ
static const int      MQ_DELTA_HARD     = 1200;   // mức tăng rất lớn -> cháy ngay
static const float    TEMP_SUSPECT      = 45.0f;  // °C
static const float    TEMP_HARD         = 65.0f;  // °C
static const float    TEMP_RISE_SUSPECT = 3.0f;   // °C tăng trong ~30 s
static const uint32_t SENSOR_HOLD_MS    = 10000;  // giữ trạng thái nghi ngờ sau khi hết điều kiện

static const float    IMG_TH_FIRE       = 0.50f;  // ngưỡng lớp fire
static const float    IMG_TH_SMOKE      = 0.50f;  // ngưỡng lớp smoke
static const uint32_t IMAGE_VALID_MS    = 120000; // kết quả ảnh còn hiệu lực trong 2 phút
static const uint32_t MUTE_MS           = 60000;  // thời gian tắt còi khi bấm nút
static const size_t   UPLOAD_MAX_NOPSRAM = 30000; // dung lượng JPEG tối đa khi không có PSRAM

// ===================== MALLOC (ưu tiên PSRAM nếu có) =====================
#if OVERRIDE_EI_MALLOC
void *ei_malloc(size_t size) {
  if (psramFound()) {
    void *p = ps_malloc(size);
    if (p) return p;
  }
  return malloc(size);
}
void *ei_calloc(size_t nitems, size_t size) {
  if (psramFound()) {
    void *p = ps_calloc(nitems, size);
    if (p) return p;
  }
  return calloc(nitems, size);
}
void ei_free(void *ptr) {
  if (ptr) free(ptr);
}
#endif

static void *allocBuf(size_t n) {
  void *p = nullptr;
  if (psramFound()) p = ps_malloc(n);
  if (!p) p = malloc(n);
  return p;
}

// ===================== TRẠNG THÁI TOÀN CỤC =====================
enum Level { LV_SAFE = 0, LV_SUSPECT = 1, LV_FIRE = 2 };
enum ImgState { IMG_NONE = 0, IMG_NEGATIVE = 1, IMG_POSITIVE = 2 };

WiFiManager wm;
WebServer server(80);
#if USE_SENSORS
DHT dht(PIN_DHT, DHT22);
#endif
bool wifiOk = false;

// --- cảm biến ---
static uint32_t bootMs = 0;
static bool     warmupDone = false;
static float    temp = NAN, hum = NAN, tempRise = 0;
static int      mqRaw = 0, mqDelta = 0;
static float    mqBase = 0;
static bool     flameNow = false;
static int      dhtFails = 0;

#define TEMP_HIST_N 15            // 15 mẫu x 2 s = 30 s
static float    tempHist[TEMP_HIST_N];
static int      tempHistN = 0, tempHistPos = 0;

static uint32_t lastDhtMs = 0, lastTickMs = 0;
static uint8_t  condTicks = 0, hardTicks = 0;
static uint32_t lastSuspectMs = 0, lastHardMs = 0;
static int      sensorLvl = 0;    // 0 bình thường, 1 nghi ngờ, 2 nguy hiểm

// --- kết quả ảnh ---
struct ImgResult {
  bool     valid = false;
  bool     positive = false;
  float    fire = 0, smoke = 0;
  uint32_t t = 0;
};
static ImgResult img;

// --- mức cảnh báo tổng hợp ---
static int         gLevel = LV_SAFE, prevLevel = LV_SAFE;
static const char *gReason = "Đang khởi động";
static uint32_t    muteUntil = 0;

// --- bộ đếm cho thực nghiệm ---
static uint32_t cntSuspect = 0, cntFire = 0, cntCleared = 0;

// ===================== TIỆN ÍCH =====================
static bool recent(uint32_t t, uint32_t now, uint32_t win) {
  return t != 0 && (now - t) < win;
}

static int imgState(uint32_t now) {
  if (!img.valid || (now - img.t) > IMAGE_VALID_MS) return IMG_NONE;
  return img.positive ? IMG_POSITIVE : IMG_NEGATIVE;
}

#if USE_SENSORS
// ===================== TẦNG 1: CẢM BIẾN =====================
static int readMQ() {
  long s = 0;
  for (int i = 0; i < 16; i++) {
    s += analogRead(PIN_MQ);
    delayMicroseconds(200);
  }
  return (int)(s / 16);
}

static void sensorTick(uint32_t now) {
  // --- MQ-2 ---
  mqRaw = readMQ();
  if (!warmupDone) {
    mqDelta = 0;
    if (now - bootMs >= MQ_WARMUP_MS) {
      warmupDone = true;
      mqBase = (float)mqRaw;
    }
  } else {
    int diff = (int)(mqRaw - mqBase);
    mqDelta = diff > 0 ? diff : 0;
    // Chỉ cập nhật đường nền khi giá trị còn thấp (tránh "học" luôn mức khói)
    if (diff < MQ_DELTA_SUSPECT / 2) mqBase += 0.02f * (mqRaw - mqBase);
  }

  // --- DHT22: đọc mỗi 2 s ---
  if (now - lastDhtMs >= 2000) {
    lastDhtMs = now;
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t)) {
      dhtFails = 0;
      temp = t;
      if (!isnan(h)) hum = h;
      tempRise = (tempHistN == TEMP_HIST_N) ? (t - tempHist[tempHistPos]) : 0;
      tempHist[tempHistPos] = t;
      tempHistPos = (tempHistPos + 1) % TEMP_HIST_N;
      if (tempHistN < TEMP_HIST_N) tempHistN++;
    } else if (++dhtFails >= 5) {
      temp = NAN;
      hum = NAN;
      tempRise = 0;
    }
  }

  // --- cảm biến lửa (tùy chọn) ---
#if USE_FLAME_SENSOR
  flameNow = (digitalRead(PIN_FLAME) == FLAME_ACTIVE_LEVEL);
#else
  flameNow = false;
#endif

  // --- đánh giá ngưỡng (có chống nhiễu 2 nhịp liên tiếp) ---
  bool tempValid = !isnan(temp);
  bool cond = warmupDone &&
              (mqDelta >= MQ_DELTA_SUSPECT ||
               (tempValid && temp >= TEMP_SUSPECT) ||
               tempRise >= TEMP_RISE_SUSPECT || flameNow);
  bool hard = warmupDone &&
              (mqDelta >= MQ_DELTA_HARD || (tempValid && temp >= TEMP_HARD));

  if (cond) { if (++condTicks >= 2) lastSuspectMs = now; } else condTicks = 0;
  if (hard) { if (++hardTicks >= 2) lastHardMs = now; } else hardTicks = 0;

  if (recent(lastHardMs, now, SENSOR_HOLD_MS)) sensorLvl = 2;
  else if (recent(lastSuspectMs, now, SENSOR_HOLD_MS)) sensorLvl = 1;
  else sensorLvl = 0;
}
#endif  // USE_SENSORS

// ===================== KẾT HỢP 2 TẦNG =====================
static void refreshLevel(uint32_t now) {
  int is = imgState(now);
  int lv;
  const char *why;

#if USE_SENSORS
  if (sensorLvl == 2) {
    lv = LV_FIRE;
    why = "Cảm biến vượt ngưỡng nguy hiểm";
  } else if (sensorLvl == 1) {
    if (is == IMG_POSITIVE) {
      lv = LV_FIRE;
      why = "Cảm biến nghi ngờ, ảnh xác nhận có lửa/khói";
    } else if (is == IMG_NEGATIVE) {
      lv = LV_SAFE;
      why = "Cảm biến nghi ngờ nhưng ảnh không thấy lửa/khói (đã loại báo giả)";
    } else {
      lv = LV_SUSPECT;
      why = "Cảm biến nghi ngờ, hãy chụp ảnh khu vực để xác minh";
    }
  } else {
    if (is == IMG_POSITIVE) {
      lv = LV_SUSPECT;
      why = "Ảnh có dấu hiệu cháy, cảm biến vẫn bình thường";
    } else {
      lv = LV_SAFE;
      why = warmupDone ? "Bình thường" : "Đang làm nóng MQ-2";
    }
  }
#else
  // PHẦN 1: chỉ dựa vào AI ảnh. Lửa -> CHÁY, chỉ có khói -> NGHI NGỜ.
  if (is == IMG_NONE) {
    lv = LV_SAFE;
    why = "Chưa có ảnh. Hãy tải ảnh lên để AI phân tích";
  } else if (img.fire >= IMG_TH_FIRE) {
    lv = LV_FIRE;
    why = "AI phát hiện lửa";
  } else if (img.smoke >= IMG_TH_SMOKE) {
    lv = LV_SUSPECT;
    why = "AI phát hiện khói";
  } else {
    lv = LV_SAFE;
    why = "AI không thấy lửa hoặc khói";
  }
#endif

  gLevel = lv;
  gReason = why;

  if (lv != prevLevel) {
    if (lv == LV_SUSPECT && prevLevel == LV_SAFE) cntSuspect++;
    if (lv == LV_FIRE && prevLevel != LV_FIRE) cntFire++;
    if (lv > prevLevel) muteUntil = 0;   // mức tăng thì còi phải kêu lại
    prevLevel = lv;
  }
}

static void updateBuzzer(uint32_t now) {
  bool on = false;
  if (now >= muteUntil) {
    if (gLevel == LV_FIRE) on = true;
    else if (gLevel == LV_SUSPECT) on = (now % 1000) < 200;   // bíp ngắt quãng
  }
  digitalWrite(PIN_BUZZER, on ? HIGH : LOW);
}

// ===================== TẦNG 2: AI ẢNH =====================
static uint8_t *g_rgb = nullptr;   // ảnh RGB888 đã về đúng kích thước mô hình

static int get_signal_data(size_t offset, size_t length, float *out_ptr) {
  for (size_t i = 0; i < length; i++) {
    size_t p = (offset + i) * 3;
    out_ptr[i] = (float)((g_rgb[p] << 16) | (g_rgb[p + 1] << 8) | g_rgb[p + 2]);
  }
  return 0;
}

static uint8_t *dec_buf = nullptr;
static uint16_t dec_w = 0, dec_h = 0;

// Giải mã JPEG -> RGB888. Dùng nhân bit để 5/6 bit trải đủ 0..255.
static bool tft_output(int16_t x, int16_t y, uint16_t w, uint16_t h, uint16_t *bitmap) {
  if (!dec_buf) return false;
  for (int16_t j = 0; j < h; j++) {
    for (int16_t i = 0; i < w; i++) {
      int16_t dx = x + i, dy = y + j;
      if (dx >= 0 && dy >= 0 && dx < dec_w && dy < dec_h) {
        uint16_t c = bitmap[j * w + i];
        uint8_t r = (c >> 11) & 0x1F;
        uint8_t g = (c >> 5) & 0x3F;
        uint8_t b = c & 0x1F;
        int idx = (dy * dec_w + dx) * 3;
        dec_buf[idx]     = (r << 3) | (r >> 2);
        dec_buf[idx + 1] = (g << 2) | (g >> 4);
        dec_buf[idx + 2] = (b << 3) | (b >> 2);
      }
    }
  }
  return true;
}

// Lấy điểm fire/smoke theo tên nhãn (không phân biệt hoa thường).
// Hỗ trợ cả mô hình phân loại và mô hình FOMO cũ.
static void readScores(const ei_impulse_result_t &r, float &fire, float &smoke) {
  fire = 0;
  smoke = 0;
#if EI_CLASSIFIER_OBJECT_DETECTION == 1
  // FOMO: chỉ trả các vùng có điểm >= .threshold trong model_variables.h
  for (uint32_t i = 0; i < r.bounding_boxes_count; i++) {
    const auto &bb = r.bounding_boxes[i];
    if (bb.value <= 0) continue;
    if (strcasecmp(bb.label, "fire") == 0) { if (bb.value > fire) fire = bb.value; }
    else if (strcasecmp(bb.label, "smoke") == 0) { if (bb.value > smoke) smoke = bb.value; }
  }
#else
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    const char *lb = r.classification[i].label;
    float v = r.classification[i].value;
    if (strcasecmp(lb, "fire") == 0) fire = v;
    else if (strcasecmp(lb, "smoke") == 0) smoke = v;
  }
#endif
}

static uint8_t *upBuf = nullptr;
static size_t   upLen = 0, upCap = 0;
static bool     upOverflow = false, upOk = false;
static String   upErr;

static void freeUp() {
  if (upBuf) { free(upBuf); upBuf = nullptr; }
}

static bool processJpeg(const uint8_t *jpg, size_t len) {
  uint16_t w = 0, h = 0;
  TJpgDec.getJpgSize(&w, &h, jpg, len);
  if (w == 0 || h == 0) { upErr = "File JPEG không hợp lệ"; return false; }
  if (w > 320 || h > 320) { upErr = "Ảnh phải được thu nhỏ (tối đa 320 px) trước khi gửi"; return false; }

  TJpgDec.setJpgScale(1);
  dec_w = w;
  dec_h = h;
  dec_buf = (uint8_t *)allocBuf((size_t)w * h * 3);
  if (!dec_buf) { upErr = "Không đủ bộ nhớ để giải mã ảnh"; return false; }

  TJpgDec.setCallback(tft_output);
  TJpgDec.drawJpg(0, 0, jpg, len);
  freeUp();   // giải phóng bộ đệm JPEG sớm để giảm đỉnh RAM

  // Vùng làm việc của hàm crop_and_interpolate cần >= kích thước ảnh nguồn
  size_t eiSize = (size_t)EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT * 3;
  size_t workSize = (size_t)dec_w * dec_h * 3;
  if (workSize > eiSize) eiSize = workSize;

  uint8_t *ei_buf = (uint8_t *)allocBuf(eiSize);
  if (!ei_buf) {
    free(dec_buf); dec_buf = nullptr;
    upErr = "Không đủ bộ nhớ để xử lý ảnh";
    return false;
  }

  // Cắt vuông ở giữa rồi đưa về đúng kích thước mô hình (FIT_SHORTEST)
  ei::image::processing::crop_and_interpolate_rgb888(
      dec_buf, dec_w, dec_h, ei_buf,
      EI_CLASSIFIER_INPUT_WIDTH, EI_CLASSIFIER_INPUT_HEIGHT);
  free(dec_buf);
  dec_buf = nullptr;

  g_rgb = ei_buf;
  ei::signal_t signal;
  signal.total_length = EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT;
  signal.get_data = &get_signal_data;

  ei_impulse_result_t result = { 0 };
  int err = run_classifier(&signal, &result, false);
  g_rgb = nullptr;
  free(ei_buf);

  if (err != EI_IMPULSE_OK) {
    upErr = "Lỗi chạy mô hình (" + String(err) + ")";
    return false;
  }

  float fire, smoke;
  readScores(result, fire, smoke);

  uint32_t now = millis();
  img.valid = true;
  img.fire = fire;
  img.smoke = smoke;
  img.positive = (fire >= IMG_TH_FIRE) || (smoke >= IMG_TH_SMOKE);
  img.t = now;

  // Ghi nhận một báo giả đã được loại bỏ
  if (!img.positive && sensorLvl == 1) cntCleared++;

  Serial.printf("IMG,%lu,fire=%.3f,smoke=%.3f,positive=%d\n",
                (unsigned long)now, fire, smoke, img.positive);
  refreshLevel(now);
  return true;
}

static void handleUpload() {
  HTTPUpload &up = server.upload();

  if (up.status == UPLOAD_FILE_START) {
    freeUp();
    upErr = "";
    upOverflow = false;
    upOk = false;
    upLen = 0;
    upCap = psramFound() ? 150000 : UPLOAD_MAX_NOPSRAM;
    upBuf = (uint8_t *)allocBuf(upCap);
    if (!upBuf) upErr = "Không đủ bộ nhớ để nhận ảnh";
  } else if (up.status == UPLOAD_FILE_WRITE) {
    if (!upBuf) return;
    if (upLen + up.currentSize <= upCap) {
      memcpy(upBuf + upLen, up.buf, up.currentSize);
      upLen += up.currentSize;
    } else {
      upOverflow = true;
    }
  } else if (up.status == UPLOAD_FILE_END) {
    if (!upBuf) return;
    if (upOverflow) upErr = "Ảnh quá lớn, cần thu nhỏ trước khi gửi";
    else upOk = processJpeg(upBuf, upLen);
    freeUp();
  } else if (up.status == UPLOAD_FILE_ABORTED) {
    freeUp();
    upErr = "Tải ảnh bị hủy";
  }
}

static void onUploadDone() {
  JsonDocument d;
  bool ok = upOk && upErr.length() == 0;
  d["ok"] = ok;
  if (ok) {
    d["fire"] = img.fire;
    d["smoke"] = img.smoke;
    d["positive"] = img.positive;
  } else {
    d["error"] = upErr.length() ? upErr : String("Không có kết quả");
  }
  String out;
  serializeJson(d, out);
  server.send(200, "application/json", out);
}

// ===================== GIAO DIỆN WEB =====================
const char PAGE[] PROGMEM = R"rawliteral(<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cảnh báo cháy ESP32</title>
<style>
:root{--bg:#f5f6f4;--card:#fff;--tx:#1d2420;--mut:#66706a;--bd:#dde1dc;--ok:#1f7a4d;--warn:#b86e00;--bad:#c62828}
@media(prefers-color-scheme:dark){:root{--bg:#121513;--card:#1b201d;--tx:#e6eae7;--mut:#99a39d;--bd:#2c332f;--ok:#4cc38a;--warn:#f0a43a;--bad:#ff6b5e}}
*{box-sizing:border-box}
body{margin:0;padding:16px;background:var(--bg);color:var(--tx);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:520px;margin:0 auto;display:grid;gap:12px}
h1{font-size:1.15rem;margin:4px 0 0}
section{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px}
#state{border-left:8px solid var(--ok)}
#state.warn{border-color:var(--warn)}
#state.bad{border-color:var(--bad)}
#lv{font-size:2rem;font-weight:700;line-height:1.1}
#state.ok #lv{color:var(--ok)}#state.warn #lv{color:var(--warn)}#state.bad #lv{color:var(--bad)}
#reason{margin:6px 0 0;color:var(--mut)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 16px;margin:0}
.grid dt{color:var(--mut);font-size:.85rem}
.grid dd{margin:0;font-size:1.25rem;font-variant-numeric:tabular-nums}
h2{font-size:.95rem;margin:0 0 8px}
.row{display:flex;flex-wrap:wrap;gap:8px}
button,label.btn{font:inherit;padding:10px 14px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--tx);cursor:pointer}
button.main,label.main{background:var(--tx);color:var(--bg);border-color:var(--tx)}
button:focus-visible,label.btn:focus-within{outline:3px solid var(--warn);outline-offset:2px}
input[type=file]{position:absolute;opacity:0;width:1px;height:1px}
small,.mut{color:var(--mut)}
#warm{color:var(--warn);margin:0}
</style></head><body><main>
<h1>Giám sát cháy ESP32</h1>
<section id="state" class="ok" aria-live="polite">
<div id="lv">...</div><p id="reason"></p><p id="warm"></p>
</section>
<section id="sens" hidden>
<h2>Cảm biến</h2>
<dl class="grid">
<div><dt>Nhiệt độ</dt><dd id="t">--</dd></div>
<div><dt>Độ ẩm</dt><dd id="h">--</dd></div>
<div><dt>Khói (MQ-2)</dt><dd id="mq">--</dd></div>
<div><dt>Tăng nhiệt / 30 s</dt><dd id="tr">--</dd></div>
</dl>
</section>
<section>
<h2 id="imgtitle">Phân tích ảnh bằng AI</h2>
<div class="row">
<label class="btn main">Chụp ảnh khu vực<input type="file" accept="image/*" capture="environment" id="cam"></label>
<label class="btn">Chọn ảnh từ máy<input type="file" accept="image/*" id="pick"></label>
</div>
<p id="imgres" class="mut">Chưa có ảnh nào.</p>
</section>
<section>
<div class="row">
<button id="mute">Tắt còi 60 s</button>
<button id="reset">Đặt lại</button>
</div>
<p class="mut" id="cnt"></p>
</section>
</main>
<script>
let SZ=96;
const $=id=>document.getElementById(id);
const f=(v,d,u)=>v==null?'--':v.toFixed(d)+u;
function showImg(r){
  if(!r.ok){$('imgres').textContent='Lỗi: '+(r.error||'không rõ');return}
  $('imgres').textContent='Lửa '+Math.round(r.fire*100)+'%, khói '+Math.round(r.smoke*100)+'% - '+(r.positive?'có dấu hiệu cháy':'không thấy dấu hiệu cháy');
}
function render(s){
  const n=['An toàn','Nghi ngờ','Cháy'],c=['ok','warn','bad'];
  $('lv').textContent=n[s.level];
  $('state').className=c[s.level];
  $('reason').textContent=s.reason;
  $('warm').textContent=s.warmup>0?'Đang làm nóng MQ-2, còn '+s.warmup+' s':'';
  $('t').textContent=f(s.temp,1,' °C');
  $('h').textContent=f(s.hum,0,' %');
  $('mq').textContent=s.mq+' (+'+s.mqDelta+')';
  $('tr').textContent=f(s.tempRise,1,' °C');
  $('sens').hidden=!s.sensors;
  $('imgtitle').textContent=s.sensors?'Xác minh bằng ảnh':'Phân tích ảnh bằng AI';
  $('cnt').textContent='Nghi ngờ: '+s.cntSuspect+' | Cháy: '+s.cntFire+(s.sensors?' | Báo giả đã loại: '+s.cntCleared:'');
}
async function poll(){
  try{const s=await(await fetch('/status')).json();SZ=s.size;render(s)}
  catch(e){$('reason').textContent='Mất kết nối với thiết bị'}
}
function sendImage(file){
  if(!file)return;
  $('imgres').textContent='Đang xử lý ảnh...';
  const img=new Image();
  img.onload=()=>{
    const c=document.createElement('canvas');c.width=c.height=SZ;
    const m=Math.min(img.width,img.height);
    c.getContext('2d').drawImage(img,(img.width-m)/2,(img.height-m)/2,m,m,0,0,SZ,SZ);
    URL.revokeObjectURL(img.src);
    c.toBlob(async b=>{
      const fd=new FormData();fd.append('image',b,'i.jpg');
      try{showImg(await(await fetch('/upload',{method:'POST',body:fd})).json())}
      catch(e){$('imgres').textContent='Lỗi: không gửi được ảnh'}
      poll();
    },'image/jpeg',0.95);
  };
  img.onerror=()=>{$('imgres').textContent='Lỗi: không đọc được ảnh'};
  img.src=URL.createObjectURL(file);
}
$('cam').onchange=e=>{sendImage(e.target.files[0]);e.target.value=''};
$('pick').onchange=e=>{sendImage(e.target.files[0]);e.target.value=''};
$('mute').onclick=()=>fetch('/mute').then(poll);
$('reset').onclick=()=>fetch('/reset').then(()=>{$('imgres').textContent='Chưa có ảnh nào.';poll()});
poll();setInterval(poll,1000);
</script></body></html>)rawliteral";

static void handleStatus() {
  uint32_t now = millis();
  JsonDocument d;
  d["level"] = gLevel;
  d["reason"] = gReason;
  d["sensorLevel"] = sensorLvl;
  d["size"] = EI_CLASSIFIER_INPUT_WIDTH;
  if (!isnan(temp)) d["temp"] = temp;
  if (!isnan(hum)) d["hum"] = hum;
  if (!isnan(temp)) d["tempRise"] = tempRise;
  d["mq"] = mqRaw;
  d["mqDelta"] = mqDelta;
  d["flame"] = flameNow;
  d["sensors"] = (bool)USE_SENSORS;
  d["warmup"] = (USE_SENSORS && !warmupDone) ? (int)((MQ_WARMUP_MS - (now - bootMs)) / 1000) : 0;
  d["muted"] = (now < muteUntil);
  d["imgState"] = imgState(now);
  d["imgFire"] = img.fire;
  d["imgSmoke"] = img.smoke;
  d["cntSuspect"] = cntSuspect;
  d["cntFire"] = cntFire;
  d["cntCleared"] = cntCleared;
  String out;
  serializeJson(d, out);
  server.send(200, "application/json", out);
}

static void handleMute() {
  muteUntil = millis() + MUTE_MS;
  server.send(200, "text/plain", "OK");
}

static void handleReset() {
  img = ImgResult();
  cntSuspect = cntFire = cntCleared = 0;
  muteUntil = 0;
  server.send(200, "text/plain", "OK");
}

// ===================== SETUP / LOOP =====================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);

#if USE_SENSORS
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_MQ, ADC_11db);
  pinMode(PIN_MQ, INPUT);
#if USE_FLAME_SENSOR
  pinMode(PIN_FLAME, INPUT);
#endif
  dht.begin();
#endif
  bootMs = millis();

  // Wi-Fi: nếu không kết nối được thì vẫn chạy tầng 1 + còi (chế độ offline)
  wm.setConfigPortalTimeout(120);
  wifiOk = wm.autoConnect("ESP32-SETUP");
  if (wifiOk) {
    Serial.print("IP: ");
    Serial.println(WiFi.localIP());

    server.on("/", HTTP_GET, []() { server.send_P(200, "text/html; charset=utf-8", PAGE); });
    server.on("/status", HTTP_GET, handleStatus);
    server.on("/upload", HTTP_POST, onUploadDone, handleUpload);
    server.on("/mute", HTTP_GET, handleMute);
    server.on("/reset", HTTP_GET, handleReset);
    server.begin();
  } else {
    Serial.println("Khong ket noi duoc Wi-Fi: chay che do offline (chi cam bien + coi)");
  }

  Serial.println("ms,temp,hum,mq,mqDelta,tempRise,sensorLvl,imgState,fire,smoke,level");
  Serial.println("SYSTEM READY");
}

void loop() {
  uint32_t now = millis();

  if (wifiOk) server.handleClient();

  if (now - lastTickMs >= 1000) {
    lastTickMs = now;
#if USE_SENSORS
    sensorTick(now);
#endif
    refreshLevel(now);
    // Log CSV mỗi giây để thu dữ liệu thực nghiệm
    Serial.printf("%lu,%.1f,%.0f,%d,%d,%.1f,%d,%d,%.2f,%.2f,%d\n",
                  (unsigned long)now, temp, hum, mqRaw, mqDelta, tempRise,
                  sensorLvl, imgState(now), img.fire, img.smoke, gLevel);
  }

  refreshLevel(now);
  updateBuzzer(now);
  delay(1);
}
