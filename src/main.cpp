// =====================================================================
//  ESP32 - Nhận diện lửa/khói từ ảnh bằng AI (Edge Impulse)
//
//  Giai đoạn 1: ESP32 + mô hình phân loại ảnh 3 lớp (fire, neutral, smoke)
//  + Web Server (tải ảnh lên) + buzzer.
//
//  Luồng: người dùng tải ảnh -> trình duyệt cắt vuông, thu nhỏ về cỡ mô hình
//         -> ESP32 giải mã JPEG -> mô hình CNN suy luận -> so ngưỡng
//         -> mức cảnh báo (An toàn / Nghi ngờ / Cháy) -> buzzer + web.
//
//    - P(fire)  >= ngưỡng fire  -> CHÁY      (buzzer kêu liên tục)
//    - P(smoke) >= ngưỡng smoke -> NGHI NGỜ  (buzzer kêu ngắt quãng)
//    - còn lại                  -> AN TOÀN
// =====================================================================
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiManager.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#include <TJpg_Decoder.h>
#include <strings.h>

// >>> Đổi dòng này nếu bạn đặt tên project Edge Impulse khác <<<
#include <fire-smoke-esp32_inferencing.h>
#include "edge-impulse-sdk/dsp/image/image.hpp"
#include "edge-impulse-sdk/porting/ei_classifier_porting.h"

#if EI_CLASSIFIER_OBJECT_DETECTION == 1
#error "Thu vien Edge Impulse trong lib/ la mo hinh FOMO cu. Hay xoa va dung thu vien phan loai anh (fire-smoke-esp32)."
#endif

// ===================== CẤU HÌNH =====================
#define PIN_BUZZER 26   // còi chủ động (đã có trên PCB)

// Nếu khi build báo "multiple definition of ei_malloc" thì đặt về 0
#define OVERRIDE_EI_MALLOC 1

// Ngưỡng cảnh báo ban đầu 40%. Hiệu chỉnh bằng thực nghiệm (precision/recall).
static const float    IMG_TH_FIRE        = 0.40f;
static const float    IMG_TH_SMOKE       = 0.40f;
static const uint32_t MUTE_MS            = 60000;   // thời gian tắt còi khi bấm nút
static const size_t   UPLOAD_MAX_NOPSRAM = 30000;   // dung lượng JPEG tối đa khi không có PSRAM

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

// ===================== TRẠNG THÁI =====================
enum Level { LV_SAFE = 0, LV_SUSPECT = 1, LV_FIRE = 2 };

WiFiManager wm;
WebServer server(80);
bool wifiOk = false;

struct ImgResult {
  bool     valid = false;
  float    fire = 0, smoke = 0, neutral = 0;
  uint32_t ms = 0;   // thời gian suy luận
};
static ImgResult img;

static int         gLevel = LV_SAFE;
static const char *gReason = "Chưa có ảnh. Hãy tải ảnh lên để AI phân tích";
static uint32_t    muteUntil = 0;
static uint32_t    cntImages = 0, cntFire = 0, cntSuspect = 0;

// ===================== MỨC CẢNH BÁO + BUZZER =====================
static void refreshLevel() {
  if (!img.valid) {
    gLevel = LV_SAFE;
    gReason = "Chưa có ảnh. Hãy tải ảnh lên để AI phân tích";
  } else if (img.fire >= IMG_TH_FIRE) {
    gLevel = LV_FIRE;
    gReason = "AI phát hiện lửa";
  } else if (img.smoke >= IMG_TH_SMOKE) {
    gLevel = LV_SUSPECT;
    gReason = "AI phát hiện khói";
  } else {
    gLevel = LV_SAFE;
    gReason = "AI không thấy lửa hoặc khói";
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

// ===================== AI ẢNH =====================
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

// Lấy điểm từng lớp theo tên nhãn (không phân biệt hoa thường).
static void readScores(const ei_impulse_result_t &r, float &fire, float &smoke, float &neutral) {
  fire = smoke = neutral = 0;
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    const char *lb = r.classification[i].label;
    float v = r.classification[i].value;
    if (strcasecmp(lb, "fire") == 0) fire = v;
    else if (strcasecmp(lb, "smoke") == 0) smoke = v;
    else if (strcasecmp(lb, "neutral") == 0) neutral = v;
  }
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
  uint32_t t0 = millis();
  int err = run_classifier(&signal, &result, false);
  uint32_t dt = millis() - t0;
  g_rgb = nullptr;
  free(ei_buf);

  if (err != EI_IMPULSE_OK) {
    // -6 thường là không đủ RAM liền khối cho mô hình (tensor arena)
    upErr = "Lỗi chạy mô hình (mã " + String(err) + "), có thể thiếu RAM";
    Serial.printf("run_classifier error %d | heap free=%u largest=%u\n",
                  err, (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap());
    return false;
  }

  img.valid = true;
  readScores(result, img.fire, img.smoke, img.neutral);
  img.ms = dt;

  cntImages++;
  if (img.fire >= IMG_TH_FIRE) cntFire++;
  else if (img.smoke >= IMG_TH_SMOKE) cntSuspect++;
  muteUntil = 0;   // kết quả mới thì còi phải kêu lại

  Serial.printf("IMG fire=%.3f smoke=%.3f neutral=%.3f | %u ms | heap free=%u largest=%u\n",
                img.fire, img.smoke, img.neutral, (unsigned)dt,
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap());
  refreshLevel();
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
    d["neutral"] = img.neutral;
    d["ms"] = img.ms;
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
<title>Nhận diện lửa và khói</title>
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
h2{font-size:.95rem;margin:0 0 8px}
.bars{display:grid;gap:8px;margin:10px 0 0}
.bar{display:grid;grid-template-columns:96px 1fr 44px;align-items:center;gap:8px;font-size:.9rem}
.track{height:10px;border-radius:5px;background:var(--bd);overflow:hidden}
.fill{height:100%;width:0;background:var(--tx)}
.row{display:flex;flex-wrap:wrap;gap:8px}
button,label.btn{font:inherit;padding:10px 14px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--tx);cursor:pointer}
label.main{background:var(--tx);color:var(--bg);border-color:var(--tx)}
button:focus-visible,label.btn:focus-within{outline:3px solid var(--warn);outline-offset:2px}
input[type=file]{position:absolute;opacity:0;width:1px;height:1px}
.mut{color:var(--mut);margin:8px 0 0;font-size:.9rem}
</style></head><body><main>
<h1>Nhận diện lửa và khói bằng AI</h1>
<section id="state" class="ok" aria-live="polite">
<div id="lv">...</div><p id="reason"></p>
</section>
<section>
<h2>Phân tích ảnh</h2>
<div class="row">
<label class="btn main">Chụp ảnh<input type="file" accept="image/*" capture="environment" id="cam"></label>
<label class="btn">Chọn ảnh từ máy<input type="file" accept="image/*" id="pick"></label>
</div>
<div class="bars">
<div class="bar"><span>Lửa</span><div class="track"><div class="fill" id="bf"></div></div><span id="pf">--</span></div>
<div class="bar"><span>Khói</span><div class="track"><div class="fill" id="bs"></div></div><span id="ps">--</span></div>
<div class="bar"><span>Bình thường</span><div class="track"><div class="fill" id="bn"></div></div><span id="pn">--</span></div>
</div>
<p class="mut" id="imgres">Chưa có ảnh nào.</p>
</section>
<section>
<div class="row">
<button id="mute">Tắt còi 60 s</button>
<button id="reset">Đặt lại</button>
</div>
<p class="mut" id="cnt"></p>
<p class="mut" id="diag"></p>
</section>
</main>
<script>
let SZ=96;
const $=id=>document.getElementById(id);
function pct(v){return Math.round(v*100)}
function bars(f,s,n){
  [['bf','pf',f],['bs','ps',s],['bn','pn',n]].forEach(a=>{
    $(a[0]).style.width=pct(a[2])+'%';$(a[1]).textContent=pct(a[2])+'%';
  });
}
function showImg(r){
  if(!r.ok){$('imgres').textContent='Lỗi: '+(r.error||'không rõ');return}
  bars(r.fire,r.smoke,r.neutral);
  $('imgres').textContent='Thời gian suy luận: '+r.ms+' ms';
}
function render(s){
  const n=['An toàn','Nghi ngờ','Cháy'],c=['ok','warn','bad'];
  $('lv').textContent=n[s.level];
  $('state').className=c[s.level];
  $('reason').textContent=s.reason;
  if(s.hasImage){bars(s.imgFire,s.imgSmoke,s.imgNeutral);$('imgres').textContent='Thời gian suy luận: '+s.ms+' ms'}
  $('cnt').textContent='Số ảnh đã phân tích: '+s.cntImages+' | Cháy: '+s.cntFire+' | Nghi ngờ: '+s.cntSuspect;
  $('diag').textContent='RAM trống: '+Math.round(s.heapFree/1024)+' KB, khối lớn nhất: '+Math.round(s.heapMax/1024)+' KB';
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
$('reset').onclick=()=>fetch('/reset').then(()=>{bars(0,0,0);$('imgres').textContent='Chưa có ảnh nào.';poll()});
poll();setInterval(poll,1000);
</script></body></html>)rawliteral";

static void handleStatus() {
  uint32_t now = millis();
  JsonDocument d;
  d["level"] = gLevel;
  d["reason"] = gReason;
  d["size"] = EI_CLASSIFIER_INPUT_WIDTH;
  d["hasImage"] = img.valid;
  d["imgFire"] = img.fire;
  d["imgSmoke"] = img.smoke;
  d["imgNeutral"] = img.neutral;
  d["ms"] = img.ms;
  d["muted"] = (now < muteUntil);
  d["cntImages"] = cntImages;
  d["cntFire"] = cntFire;
  d["cntSuspect"] = cntSuspect;
  d["heapFree"] = (uint32_t)ESP.getFreeHeap();
  d["heapMax"] = (uint32_t)ESP.getMaxAllocHeap();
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
  cntImages = cntFire = cntSuspect = 0;
  muteUntil = 0;
  refreshLevel();
  server.send(200, "text/plain", "OK");
}

// ===================== SETUP / LOOP =====================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);

  // Lần đầu: kết nối Wi-Fi qua mạng "ESP32-SETUP". Hết thời gian chờ thì chạy offline.
  wm.setConfigPortalTimeout(120);
  wifiOk = wm.autoConnect("ESP32-SETUP");
  if (wifiOk) {
    Serial.print("IP: ");
    Serial.println(WiFi.localIP());
    Serial.printf("Heap free=%u, largest block=%u\n",
                  (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap());

    server.on("/", HTTP_GET, []() { server.send_P(200, "text/html; charset=utf-8", PAGE); });
    server.on("/status", HTTP_GET, handleStatus);
    server.on("/upload", HTTP_POST, onUploadDone, handleUpload);
    server.on("/mute", HTTP_GET, handleMute);
    server.on("/reset", HTTP_GET, handleReset);
    server.begin();
  } else {
    Serial.println("Khong ket noi duoc Wi-Fi");
  }

  refreshLevel();
  Serial.println("SYSTEM READY");
}

void loop() {
  if (wifiOk) server.handleClient();
  updateBuzzer(millis());
  delay(1);
}
