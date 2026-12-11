// WiSense device firmware (see docs/how-it-works.md, section 5 and appendix A1 to A5).
//
// One binary for every device. The stored "kind" decides what runs:
//   bit0 (1)  mesh CSI node: ESP-NOW sensing broadcasts + CSI of frames heard from other nodes
//   bit1 (2)  HLK-LD2450 radar on UART2 (RX=GPIO16, TX=GPIO17, 256000 8N1)
//
// Tasks and who owns what:
//   WiFi task (IDF)   csiCb(): read sender id + seq from the frame, push CSI to a queue, return.
//   ws_tx             sensing broadcast, steady period (xTaskDelayUntil), per-device phase.
//   ws_net            the only user of the UDP socket: CSI batches, HELLO, RADAR, CONFIG receive.
//   loop() (Arduino)  USB serial provisioning, WiFi supervision, DNS, STAT lines.
//   esp_timer         LED.
//
// Boxes are set up over USB with tools/provision.py (CFG line, stored in flash).
//
// WiFi is driven with the ESP-IDF API directly (not the Arduino WiFi class) so that the
// station, ESP-NOW and CSI settings are all in one place and nothing else touches them.
#include <Arduino.h>
#include <Preferences.h>

#include "esp_event.h"
#include "esp_idf_version.h"
#include "esp_mac.h"
#include "esp_memory_utils.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/netdb.h"
#include "lwip/sockets.h"

#include "proto.h"

// Built and checked with Arduino core 3.3.12 = ESP-IDF 5.5.5 (see platformio.ini). Older cores
// miss esp_now_set_peer_rate_config() or the frame pointers in wifi_csi_info_t.
#if ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 5, 0)
#error "WiSense firmware needs Arduino core 3.3.x (ESP-IDF 5.5.x)"
#endif

static const int LED_PIN = 2;
static const int RADAR_RX_PIN = 16;  // ESP32 receives on this pin (radar TX)
static const int RADAR_TX_PIN = 17;  // ESP32 sends on this pin (radar RX)

static const uint8_t BCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// ------------------------------------------------------------------ stored configuration

struct DevCfg {
  bool valid;
  char ssid[33];
  char pass[65];
  char host[64];
  uint16_t port;
  uint8_t token[8];
  uint8_t id;
  uint8_t kind;
};

static DevCfg g_cfg;
static uint8_t g_mac[6];

static bool cfgLoad(DevCfg &c) {
  memset(&c, 0, sizeof(c));
  Preferences p;
  if (!p.begin("wisense", true)) return false;  // namespace does not exist yet
  bool ok = p.getUChar("ok", 0) == 1;
  if (ok) {
    p.getString("ssid", c.ssid, sizeof(c.ssid));
    p.getString("pass", c.pass, sizeof(c.pass));
    p.getString("host", c.host, sizeof(c.host));
    c.port = p.getUShort("port", WS_DEFAULT_PORT);
    ok = p.getBytes("token", c.token, sizeof(c.token)) == sizeof(c.token);
    c.id = p.getUChar("id", 0);
    c.kind = p.getUChar("kind", 0);
  }
  p.end();
  if (!ok || !c.ssid[0] || !c.host[0] || c.port == 0 || c.id == 0 || (c.kind & 3) == 0) {
    memset(&c, 0, sizeof(c));
    return false;
  }
  c.valid = true;
  return true;
}

static bool cfgSave(const DevCfg &c) {
  Preferences p;
  if (!p.begin("wisense", false)) return false;
  p.clear();
  p.putString("ssid", c.ssid);
  p.putString("pass", c.pass);
  p.putString("host", c.host);
  p.putUShort("port", c.port);
  p.putBytes("token", c.token, sizeof(c.token));
  p.putUChar("id", c.id);
  p.putUChar("kind", c.kind);
  bool ok = p.putUChar("ok", 1) == 1;  // written last: a half-written config is not valid
  p.end();
  if (!ok) return false;
  DevCfg r;  // read back and compare: "CFG OK" must mean it is really stored
  return cfgLoad(r) && !strcmp(r.ssid, c.ssid) && !strcmp(r.pass, c.pass) &&
         !strcmp(r.host, c.host) && r.port == c.port && !memcmp(r.token, c.token, 8) &&
         r.id == c.id && r.kind == c.kind;
}

static void cfgWipe() {
  Preferences p;
  if (p.begin("wisense", false)) {
    p.clear();
    p.end();
  }
}

// ------------------------------------------------------------------ shared state

// Link state, written by the WiFi/IP event handler.
static volatile bool g_assoc = false;         // associated to the AP
static volatile bool g_has_ip = false;        // DHCP done
static volatile bool g_need_connect = false;  // loop() should call esp_wifi_connect()
static volatile bool g_evt_got_ip = false;    // loop() should resolve the hub and send HELLO now
static volatile uint32_t g_ip = 0;            // lwIP order: bytes in memory are a, b, c, d

// Hub.
static volatile uint32_t g_hub_ip = 0;  // lwIP order, 0 = not resolved yet
static volatile bool g_cfg_seen = false;
static volatile uint32_t g_last_cfg_ms = 0;
static volatile bool g_hello_now = false;

// Runtime settings from the CONFIG datagram.
static volatile uint8_t g_rate = WS_DEFAULT_RATE_HZ;
static volatile bool g_csi_on = true;
static volatile bool g_reboot_req = false;
static volatile bool g_identify = false;
static volatile uint32_t g_identify_until_ms = 0;
static portMUX_TYPE g_lockMux = portMUX_INITIALIZER_UNLOCKED;
static uint8_t g_lock_want[6] = {0};  // BSSID the hub wants (all zero = no lock); guarded by g_lockMux

// Counters (each one is written by a single task).
static volatile uint32_t g_tx_count = 0;      // sensing frames handed to the radio (== next seq)
static volatile uint32_t g_csi_sent = 0;      // CSI records sent to the hub
static volatile uint32_t g_radar_frames = 0;  // valid radar frames parsed

static QueueHandle_t s_csiQ = NULL;
static volatile bool g_now_ready = false;

static inline bool hubAlive() {
  uint32_t last = g_last_cfg_ms;  // read before millis(): the difference can never go negative
  return g_cfg_seen && (uint32_t)(millis() - last) <= 10000;
}

// ------------------------------------------------------------------ WiFi station

static esp_netif_t *s_netif = NULL;
static bool s_sta_dirty = false;    // loop(): station config must be re-applied before connecting
static bool s_lock_active = false;  // loop(): connect only to s_lock_bssid
static uint8_t s_lock_bssid[6];

static void onEvent(void *arg, esp_event_base_t base, int32_t id, void *data) {
  if (base == WIFI_EVENT) {
    if (id == WIFI_EVENT_STA_START) {
      g_need_connect = true;
    } else if (id == WIFI_EVENT_STA_CONNECTED) {
      g_assoc = true;
    } else if (id == WIFI_EVENT_STA_DISCONNECTED) {
      g_has_ip = false;
      g_ip = 0;
      g_assoc = false;
      g_need_connect = true;
    }
  } else if (base == IP_EVENT) {
    if (id == IP_EVENT_STA_GOT_IP) {
      const ip_event_got_ip_t *e = (const ip_event_got_ip_t *)data;
      g_ip = e->ip_info.ip.addr;
      g_has_ip = true;
      g_evt_got_ip = true;
    } else if (id == IP_EVENT_STA_LOST_IP) {
      g_has_ip = false;
      g_ip = 0;
    }
  }
}

static esp_err_t applyStaConfig() {
  wifi_config_t wc;
  memset(&wc, 0, sizeof(wc));
  // ssid[32] and password[64] are not NUL-terminated when completely full; strncpy is right here.
  strncpy((char *)wc.sta.ssid, g_cfg.ssid, sizeof(wc.sta.ssid));
  strncpy((char *)wc.sta.password, g_cfg.pass, sizeof(wc.sta.password));
  wc.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;  // several APs with this SSID: take the strongest
  wc.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
  wc.sta.threshold.authmode = g_cfg.pass[0] ? WIFI_AUTH_WPA_PSK : WIFI_AUTH_OPEN;
  wc.sta.pmf_cfg.capable = true;
  wc.sta.pmf_cfg.required = false;
  wc.sta.sae_pwe_h2e = WPA3_SAE_PWE_BOTH;
  if (s_lock_active) {
    wc.sta.bssid_set = true;
    memcpy(wc.sta.bssid, s_lock_bssid, 6);
  }
  s_sta_dirty = false;
  return esp_wifi_set_config(WIFI_IF_STA, &wc);
}

static esp_err_t wifiStart(esp_err_t *bwErr, esp_err_t *psErr) {
  esp_err_t e = esp_netif_init();
  if (e != ESP_OK && e != ESP_ERR_INVALID_STATE) return e;
  e = esp_event_loop_create_default();
  if (e != ESP_OK && e != ESP_ERR_INVALID_STATE) return e;
  s_netif = esp_netif_create_default_wifi_sta();
  if (!s_netif) return ESP_FAIL;
  char hn[20];
  snprintf(hn, sizeof(hn), "wisense-%u", (unsigned)g_cfg.id);
  esp_netif_set_hostname(s_netif, hn);

  wifi_init_config_t ic = WIFI_INIT_CONFIG_DEFAULT();
  if ((e = esp_wifi_init(&ic)) != ESP_OK) return e;
  esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &onEvent, NULL, NULL);
  esp_event_handler_instance_register(IP_EVENT, ESP_EVENT_ANY_ID, &onEvent, NULL, NULL);
  esp_wifi_set_storage(WIFI_STORAGE_RAM);  // credentials live in our own NVS namespace only
  if ((e = esp_wifi_set_mode(WIFI_MODE_STA)) != ESP_OK) return e;
  if ((e = applyStaConfig()) != ESP_OK) return e;
  // 20 MHz only: with a 40 MHz association the 64 LLTF subcarriers land on a shifted index range.
  *bwErr = esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  if ((e = esp_wifi_start()) != ESP_OK) return e;
  if (*bwErr != ESP_OK) *bwErr = esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
  *psErr = esp_wifi_set_ps(WIFI_PS_NONE);  // contract: power save MUST be off
  return ESP_OK;
}

// ------------------------------------------------------------------ CSI of sensing frames
//
// The CSI callback runs in the WiFi task and gets a pointer to the received frame. An ESP-NOW
// frame body starts 15 bytes after the 24-byte MAC header (8 bytes vendor action header + 7 bytes
// vendor element header), so the sender id and seq are read from the very frame the CSI was
// measured on. CSI of any other frame (beacons, other traffic) is dropped, never sent.

static inline bool csiWanted() { return g_csi_on && g_has_ip && g_hub_ip != 0; }

// Returns the 12-byte WiSense body inside an ESP-NOW vendor action frame, or NULL.
// p points just after the 24-byte 802.11 MAC header.
static inline const uint8_t *sensingBody(const uint8_t *p) {
  // The pointer comes from the closed WiFi library. Frames live in data RAM; anything else
  // (NULL, a stale or never-set value) is refused instead of being read.
  if (!p || !esp_ptr_in_dram(p) || !esp_ptr_in_dram(p + 26)) return NULL;
  if (p[0] != 0x7F || p[8] != 0xDD) return NULL;  // vendor action category, vendor element id
  if (p[1] != p[10] || p[2] != p[11] || p[3] != p[12]) return NULL;  // same OUI in both headers
  const uint8_t *b = p + 15;
  if (b[0] != 'W' || b[1] != 'S' || b[2] != WS_PROTO_VER) return NULL;
  if (b[8] | b[9] | b[10] | b[11]) return NULL;  // reserved u32 must be 0
  return b;
}

static void csiCb(void *ctx, wifi_csi_info_t *info) {
  const int64_t now = esp_timer_get_time();  // rx_us: same clock as now_us in the header
  if (!info || !info->buf || !csiWanted()) return;
  if (info->len != WS_CSI_LEN) return;  // only 128-byte LLTF CSI is used (csi_len is a u8)
  // a sensing frame is at least 24 hdr + 15 + 12 body = 51 bytes
  if (info->rx_ctrl.rx_state != 0 || info->rx_ctrl.sig_len < 51) return;
  if (info->payload_len != 0 && info->payload_len < 27) return;
  const uint8_t *b = sensingBody(info->payload);
  if (!b && info->hdr) b = sensingBody(info->hdr + 24);
  if (!b) return;

  static bool lastValid = false;
  static uint8_t lastTx = 0;
  static uint32_t lastSeq = 0;
  WsCsiRec r;
  r.tx_id = b[3];
  memcpy(&r.seq, b + 4, 4);
  if (lastValid && r.tx_id == lastTx && r.seq == lastSeq) return;  // same frame reported twice
  lastValid = true;
  lastTx = r.tx_id;
  lastSeq = r.seq;

  r.rssi = (int8_t)info->rx_ctrl.rssi;
  r.noise = (int8_t)info->rx_ctrl.noise_floor;
  r.csi_len = WS_CSI_LEN;
  r.rx_us = (uint32_t)now;
  memcpy(r.csi, info->buf, WS_CSI_LEN);
  if (info->first_word_invalid) memset(r.csi, 0, 4);  // ESP32 hardware limitation
  xQueueSend(s_csiQ, &r, 0);  // never block the WiFi task; a full queue drops the record
}

// ESP-NOW defaults to 1 Mbit/s DSSS (no LLTF, so no CSI). 6 Mbit/s 802.11g is OFDM, non-HT.
// Two calls on purpose: the interface-wide one is the default for every peer without its own
// rate, the per-peer one (the supported API in IDF 5.5) then overrides it for the broadcast
// peer. Both ask for the same rate, so whichever of them the WiFi library honours, frames
// leave at 6 Mbit/s. If 11g is refused for the peer, HT20 MCS0 (also OFDM, same 128-byte LLTF
// CSI) is tried.
static esp_err_t nowSetRate() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_6M);
#pragma GCC diagnostic pop
  esp_now_rate_config_t rc;
  memset(&rc, 0, sizeof(rc));
  rc.phymode = WIFI_PHY_MODE_11G;
  rc.rate = WIFI_PHY_RATE_6M;
  rc.ersu = false;
  rc.dcm = false;
  const esp_err_t e = esp_now_set_peer_rate_config(BCAST, &rc);
  if (e == ESP_OK) return e;
  rc.phymode = WIFI_PHY_MODE_HT20;
  rc.rate = WIFI_PHY_RATE_MCS0_LGI;
  return esp_now_set_peer_rate_config(BCAST, &rc) == ESP_OK ? ESP_OK : e;
}

struct MeshInit {
  esp_err_t now, peer, rate, csi;
};

static void meshStart(MeshInit &r) {
  memset(&r, 0, sizeof(r));
  r.now = esp_now_init();
  if (r.now == ESP_OK) {
    esp_now_peer_info_t peer;
    memset(&peer, 0, sizeof(peer));
    memcpy(peer.peer_addr, BCAST, 6);
    peer.channel = 0;          // 0 = whatever channel the station is on (follows the router)
    peer.ifidx = WIFI_IF_STA;  // contract: ESP-NOW on the station interface
    peer.encrypt = false;
    r.peer = esp_now_add_peer(&peer);
    r.rate = nowSetRate();
    g_now_ready = (r.peer == ESP_OK);
  }
  wifi_csi_config_t cc;
  memset(&cc, 0, sizeof(cc));
  cc.lltf_en = true;  // contract: LLTF only -> 128 bytes
  cc.htltf_en = false;
  cc.stbc_htltf2_en = false;
  cc.ltf_merge_en = true;
  cc.channel_filter_en = false;
  cc.manu_scale = false;
  cc.shift = 0;
  r.csi = esp_wifi_set_csi_config(&cc);
  if (r.csi == ESP_OK) r.csi = esp_wifi_set_csi_rx_cb(csiCb, NULL);
  if (r.csi == ESP_OK) r.csi = esp_wifi_set_csi(true);
}

// ------------------------------------------------------------------ sensing broadcast task

static void txTask(void *arg) {
  WsSense f;
  f.magic[0] = 'W';
  f.magic[1] = 'S';
  f.ver = WS_PROTO_VER;
  f.dev_id = g_cfg.id;
  f.seq = 0;
  f.reserved = 0;
  const uint32_t usPerTick = 1000000UL / configTICK_RATE_HZ;
  TickType_t last = xTaskGetTickCount();
  uint32_t accUs = 0;
  uint8_t curRate = 0;
  bool running = false;
  for (;;) {
    const uint8_t rate = g_rate;
    if (rate == 0 || !g_assoc || !g_now_ready) {  // rate 0 = stop; no AP = no channel to sense on
      running = false;
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }
    const uint32_t periodUs = 1000000UL / rate;
    if (!running || rate != curRate) {
      running = true;
      curRate = rate;
      accUs = 0;
      // Per-device phase inside the period, so nodes that (re)start together do not all
      // transmit at the same instant. Golden-ratio steps (40503 / 65536 = 0.618): ids 1..8 ->
      // 62, 24, 85, 47, 9, 71, 33, 94 % of a period, and radar ids (101..) fall in between.
      const uint32_t phaseUs = (uint32_t)(((uint64_t)periodUs * ((g_cfg.id * 40503u) & 0xFFFFu)) >> 16);
      vTaskDelay(phaseUs / usPerTick);
      last = xTaskGetTickCount();
    }
    f.seq = g_tx_count;  // seq starts at 0 on boot, +1 per frame handed to the radio
    if (esp_now_send(BCAST, (const uint8_t *)&f, sizeof(f)) == ESP_OK) g_tx_count = g_tx_count + 1;

    // Steady period: whole ticks, with the sub-tick remainder carried over (30 Hz -> 33,33,34 ms).
    accUs += periodUs;
    TickType_t ticks = accUs / usPerTick;
    accUs -= ticks * usPerTick;
    if (ticks == 0) ticks = 1;
    if (xTaskDelayUntil(&last, ticks) == pdFALSE) {
      // We are late. Do not send a burst to catch up; restart the grid from now.
      if ((TickType_t)(xTaskGetTickCount() - last) > 2 * ticks) last = xTaskGetTickCount();
    }
  }
}

// ------------------------------------------------------------------ UDP task (ws_net)

static int s_sock = -1;
static int s_send_fail_run = 0;
static uint8_t s_dg[WS_MAX_DGRAM];  // CSI datagram being filled
static size_t s_dgLen = sizeof(WsHdr);
static uint16_t s_dgCount = 0;
static int64_t s_dgFirstUs = 0;
static bool s_seq_known = false;  // first CONFIG after boot only sets the baseline cfg_seq
static uint16_t s_last_seq = 0;
static uint32_t s_last_radar_ms = 0;
static bool s_radar_seen = false;

static bool openSocket() {
  int s = lwip_socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (s < 0) return false;
  struct sockaddr_in a;
  memset(&a, 0, sizeof(a));
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_ANY);
  a.sin_port = 0;  // any local port: the hub answers to the source address of each HELLO
  if (lwip_bind(s, (struct sockaddr *)&a, sizeof(a)) != 0) {
    lwip_close(s);
    return false;
  }
  int fl = lwip_fcntl(s, F_GETFL, 0);
  lwip_fcntl(s, F_SETFL, (fl < 0 ? 0 : fl) | O_NONBLOCK);
  s_sock = s;
  return true;
}

static void fillHdr(uint8_t *buf, uint8_t type, uint16_t count) {
  WsHdr h;
  h.magic[0] = 'W';
  h.magic[1] = 'S';
  h.ver = WS_PROTO_VER;
  h.type = type;
  h.dev_id = g_cfg.id;
  h.kind = g_cfg.kind;
  h.count = count;
  memcpy(h.token, g_cfg.token, 8);
  h.now_us = (uint64_t)esp_timer_get_time();
  memcpy(buf, &h, sizeof(h));
}

static bool udpSend(const uint8_t *buf, size_t len) {
  const uint32_t ip = g_hub_ip;
  if (s_sock < 0 || !g_has_ip || ip == 0) return false;
  struct sockaddr_in to;
  memset(&to, 0, sizeof(to));
  to.sin_family = AF_INET;
  to.sin_port = htons(g_cfg.port);
  to.sin_addr.s_addr = ip;
  int r = lwip_sendto(s_sock, buf, len, 0, (struct sockaddr *)&to, sizeof(to));
  if (r == (int)len) {
    s_send_fail_run = 0;
    return true;
  }
  if (++s_send_fail_run >= 100) {  // something is wrong with the socket: make a new one
    lwip_close(s_sock);
    s_sock = -1;
    s_send_fail_run = 0;
  }
  return false;
}

static void csiFlush() {
  if (s_dgCount == 0) return;
  fillHdr(s_dg, WS_T_CSI, s_dgCount);
  if (udpSend(s_dg, s_dgLen)) g_csi_sent = g_csi_sent + s_dgCount;
  s_dgLen = sizeof(WsHdr);
  s_dgCount = 0;
}

static void csiAppend(const WsCsiRec &rec) {
  const size_t need = 12 + (size_t)rec.csi_len;
  if (need > sizeof(WsCsiRec)) return;                // cannot happen: csi_len is always 128 here
  if (s_dgLen + need > WS_MAX_DGRAM) csiFlush();      // would not fit
  if (s_dgCount == 0) s_dgFirstUs = esp_timer_get_time();
  memcpy(s_dg + s_dgLen, &rec, need);
  s_dgLen += need;
  s_dgCount++;
  if (s_dgLen + sizeof(WsCsiRec) > WS_MAX_DGRAM) csiFlush();  // full: no room for one more record
}

static void sendHello() {
  uint8_t buf[sizeof(WsHdr) + sizeof(WsHello)];
  WsHello b;
  memset(&b, 0, sizeof(b));
  memcpy(b.mac, g_mac, 6);
  wifi_ap_record_t ap;
  if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
    memcpy(b.bssid, ap.bssid, 6);
    b.wifi_rssi = ap.rssi;
    b.channel = ap.primary;
  }
  b.fw_ver = WS_FW_VER;
  b.uptime_s = (uint32_t)(esp_timer_get_time() / 1000000);
  b.rate_hz = g_rate;
  uint8_t flags = 0;
  if ((g_cfg.kind & WS_KIND_NODE) && g_csi_on) flags |= 0x01;
  if (s_radar_seen && (uint32_t)(millis() - s_last_radar_ms) < 2000) flags |= 0x02;
  b.flags = flags;
  b.free_heap = esp_get_free_heap_size();
  b.tx_count = g_tx_count;
  b.csi_count = g_csi_sent;
  b.radar_frames = g_radar_frames;
  b.ip = g_ip;
  fillHdr(buf, WS_T_HELLO, 0);
  memcpy(buf + sizeof(WsHdr), &b, sizeof(b));
  udpSend(buf, sizeof(buf));
}

static void handleConfig(const uint8_t *buf, int n) {
  if (n < (int)(sizeof(WsCfgHdr) + sizeof(WsCfgBody))) return;
  WsCfgHdr h;
  WsCfgBody b;
  memcpy(&h, buf, sizeof(h));
  memcpy(&b, buf + sizeof(h), sizeof(b));
  if (h.magic[0] != 'W' || h.magic[1] != 'S' || h.ver != WS_PROTO_VER) return;
  if (h.type != WS_T_CONFIG || h.dev_id != g_cfg.id) return;
  if (memcmp(h.token, g_cfg.token, 8) != 0) return;

  g_rate = b.rate_hz;
  g_csi_on = b.csi_on != 0;
  if (!s_seq_known) {
    // The hub repeats its CONFIG on every HELLO. If the first one after boot could trigger
    // reboot = 1, a device would restart forever. So the first one only sets the baseline.
    s_seq_known = true;
    s_last_seq = b.cfg_seq;
  } else if (b.cfg_seq != s_last_seq) {
    s_last_seq = b.cfg_seq;
    if (b.identify_s > 0) {
      g_identify_until_ms = millis() + (uint32_t)b.identify_s * 1000u;
      g_identify = true;
    }
    if (b.reboot == 1) g_reboot_req = true;
  }
  portENTER_CRITICAL(&g_lockMux);
  memcpy(g_lock_want, b.lock_bssid, 6);
  portEXIT_CRITICAL(&g_lockMux);

  g_last_cfg_ms = millis();
  g_cfg_seen = true;
}

static void rxService() {
  uint8_t rx[64];
  for (int i = 0; i < 8; i++) {
    struct sockaddr_in from;
    socklen_t fl = sizeof(from);
    int n = lwip_recvfrom(s_sock, rx, sizeof(rx), MSG_DONTWAIT, (struct sockaddr *)&from, &fl);
    if (n < 0) break;
    handleConfig(rx, n);
  }
}

// LD2450: 30-byte frames, header AA FF 03 00, 3 targets x 8 bytes, tail 55 CC.
// Same parsing as the tested radar_dashboard project.
static inline int16_t ldSign(uint16_t v) {  // LD2450 sign bit: bit15 = 1 -> positive
  return (v & 0x8000) ? (int16_t)(v & 0x7FFF) : (int16_t) - (int16_t)(v & 0x7FFF);
}

static void radarFrame(const uint8_t *f, uint32_t tUs) {
  WsRadarRec rec;
  memset(&rec, 0, sizeof(rec));  // empty slots stay all zero
  rec.t_us = tUs;
  uint8_t n = 0;
  for (int i = 0; i < 3; i++) {
    const uint8_t *b = f + 4 + 8 * i;
    uint16_t r[4];
    for (int k = 0; k < 4; k++) r[k] = (uint16_t)(b[2 * k] | (b[2 * k + 1] << 8));
    if (!(r[0] || r[1] || r[2] || r[3])) continue;
    WsRadarTarget &t = rec.t[n++];  // valid targets first, so slots 0..n-1 are the valid ones
    t.x_mm = ldSign(r[0]);
    t.y_mm = ldSign(r[1]);
    t.v_cms = ldSign(r[2]);
    t.res_mm = r[3];
  }
  rec.n = n;
  g_radar_frames = g_radar_frames + 1;
  s_last_radar_ms = millis();
  s_radar_seen = true;

  uint8_t buf[sizeof(WsHdr) + sizeof(WsRadarRec)];
  fillHdr(buf, WS_T_RADAR, 1);
  memcpy(buf + sizeof(WsHdr), &rec, sizeof(rec));
  udpSend(buf, sizeof(buf));  // right away, one frame per datagram (10 Hz)
}

static void radarService() {
  static const uint8_t HDR[4] = {0xAA, 0xFF, 0x03, 0x00};
  static uint8_t frame[30];
  static int flen = 0;
  int budget = 600;  // at most 20 frames per call, so this never starves the CSI batching
  while (budget-- > 0 && Serial2.available()) {
    const uint8_t c = (uint8_t)Serial2.read();
    if (flen < 4 && c != HDR[flen]) {  // still looking for the header
      flen = (c == HDR[0]) ? 1 : 0;
      if (flen) frame[0] = c;
      continue;
    }
    frame[flen++] = c;
    if (flen == 30) {
      if (frame[28] == 0x55 && frame[29] == 0xCC) radarFrame(frame, (uint32_t)esp_timer_get_time());
      flen = 0;
    }
  }
}

static void netTask(void *arg) {
  const bool radar = (g_cfg.kind & WS_KIND_RADAR) != 0;
  const TickType_t idleWait = pdMS_TO_TICKS(radar ? 5 : 10);
  int64_t lastHelloUs = -10000000;
  for (;;) {
    if (s_sock < 0 && !openSocket()) {
      vTaskDelay(pdMS_TO_TICKS(500));
      continue;
    }

    // Wait for CSI, but never past the 40 ms flush deadline of the datagram being filled.
    TickType_t wait = idleWait;
    if (s_dgCount) {
      const int64_t left = 40000 - (esp_timer_get_time() - s_dgFirstUs);
      if (left <= 0) {
        wait = 0;
      } else {
        const TickType_t t = pdMS_TO_TICKS((left + 999) / 1000);
        if (t < wait) wait = t;
      }
    }
    WsCsiRec rec;
    if (xQueueReceive(s_csiQ, &rec, wait) == pdTRUE) {
      int n = 0;
      do {
        csiAppend(rec);
      } while (++n < 64 && xQueueReceive(s_csiQ, &rec, 0) == pdTRUE);
    }
    if (s_dgCount && esp_timer_get_time() - s_dgFirstUs >= 40000) csiFlush();

    if (radar) radarService();

    const int64_t now = esp_timer_get_time();
    if (g_has_ip && g_hub_ip != 0 && (g_hello_now || now - lastHelloUs >= 2000000)) {
      g_hello_now = false;
      lastHelloUs = now;
      sendHello();
    }
    if (s_sock >= 0) rxService();
  }
}

// ------------------------------------------------------------------ LED (GPIO2)
// off = no WiFi; slow blink = WiFi but no hub reply; solid = hub replying; fast blink = identify.

static void ledTick(void *arg) {
  static uint32_t n = 0;
  n++;  // 50 ms steps
  bool on;
  if (g_identify && (int32_t)(g_identify_until_ms - millis()) <= 0) g_identify = false;
  if (g_identify) on = (n & 1) != 0;          // 10 Hz
  else if (!g_has_ip) on = false;
  else if (hubAlive()) on = true;
  else on = (n % 20) < 10;                    // 1 Hz
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

// ------------------------------------------------------------------ USB serial provisioning

static void printBanner() {
  Serial.printf("WISENSE fw=%u mac=%02X:%02X:%02X:%02X:%02X:%02X id=%u kind=%u cfg=%u\n",
                (unsigned)WS_FW_VER, g_mac[0], g_mac[1], g_mac[2], g_mac[3], g_mac[4], g_mac[5],
                (unsigned)g_cfg.id, (unsigned)g_cfg.kind, g_cfg.valid ? 1u : 0u);
}

static int hexVal(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// URL percent-decoding in place. Fails on a broken escape or a decoded NUL byte.
static bool pctDecode(char *s) {
  char *o = s;
  for (char *p = s; *p;) {
    if (*p == '%') {
      const int h = hexVal(p[1]);
      const int l = (h >= 0) ? hexVal(p[2]) : -1;
      if (l < 0) return false;
      const char c = (char)(h * 16 + l);
      if (c == 0) return false;
      *o++ = c;
      p += 3;
    } else {
      *o++ = *p++;
    }
  }
  *o = 0;
  return true;
}

static bool parseUint(const char *s, uint32_t maxVal, uint32_t *out) {
  if (!*s) return false;
  uint32_t v = 0;
  for (; *s; s++) {
    if (*s < '0' || *s > '9') return false;
    v = v * 10 + (uint32_t)(*s - '0');
    if (v > maxVal) return false;
  }
  *out = v;
  return true;
}

// Parses "ssid=..;pass=..;host=..;port=..;token=..;id=..;kind=.." (modifies args).
// Returns NULL on success, else a short reason.
static const char *parseCfg(char *args, DevCfg &c) {
  memset(&c, 0, sizeof(c));
  c.port = WS_DEFAULT_PORT;
  bool hSsid = false, hHost = false, hToken = false, hId = false, hKind = false;
  char *save = NULL;
  for (char *tok = strtok_r(args, ";", &save); tok; tok = strtok_r(NULL, ";", &save)) {
    while (*tok == ' ') tok++;
    char *eq = strchr(tok, '=');
    if (!eq) return "field without =";
    *eq = 0;
    const char *k = tok;
    char *v = eq + 1;
    if (!pctDecode(v)) return "bad percent-encoding";
    const size_t vl = strlen(v);
    uint32_t u = 0;
    if (!strcmp(k, "ssid")) {
      if (vl < 1 || vl > 32) return "ssid must be 1..32 bytes";
      memcpy(c.ssid, v, vl + 1);
      hSsid = true;
    } else if (!strcmp(k, "pass")) {
      if (vl > 64) return "pass must be at most 64 bytes";
      memcpy(c.pass, v, vl + 1);
    } else if (!strcmp(k, "host")) {
      if (vl < 1 || vl > sizeof(c.host) - 1) return "host must be 1..63 bytes";
      memcpy(c.host, v, vl + 1);
      hHost = true;
    } else if (!strcmp(k, "port")) {
      if (!parseUint(v, 65535, &u) || u == 0) return "port must be 1..65535";
      c.port = (uint16_t)u;
    } else if (!strcmp(k, "token")) {
      if (vl != 16) return "token must be 16 hex chars";
      for (int i = 0; i < 8; i++) {
        const int h = hexVal(v[2 * i]), l = hexVal(v[2 * i + 1]);
        if (h < 0 || l < 0) return "token must be 16 hex chars";
        c.token[i] = (uint8_t)(h * 16 + l);
      }
      hToken = true;
    } else if (!strcmp(k, "id")) {
      if (!parseUint(v, 255, &u) || u == 0) return "id must be 1..255";
      c.id = (uint8_t)u;
      hId = true;
    } else if (!strcmp(k, "kind")) {
      if (!parseUint(v, 3, &u) || u == 0) return "kind must be 1..3";
      c.kind = (uint8_t)u;
      hKind = true;
    }  // unknown keys are ignored
  }
  if (!hSsid) return "ssid missing";
  if (!hHost) return "host missing";
  if (!hToken) return "token missing";
  if (!hId) return "id missing";
  if (!hKind) return "kind missing";
  c.valid = true;
  return NULL;
}

static void restartSoon() {
  Serial.flush();
  delay(300);
  ESP.restart();
}

static void handleLine(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  size_t n = strlen(line);
  while (n && (line[n - 1] == ' ' || line[n - 1] == '\t')) line[--n] = 0;
  if (!strcmp(line, "INFO")) {
    printBanner();
  } else if (!strcmp(line, "WIPE")) {
    cfgWipe();
    Serial.println("WIPE OK");
    restartSoon();
  } else if (!strncmp(line, "CFG ", 4)) {
    DevCfg c;
    const char *err = parseCfg(line + 4, c);
    if (err) {
      Serial.printf("CFG ERR %s\n", err);
    } else if (!cfgSave(c)) {
      Serial.println("CFG ERR could not write NVS");
    } else {
      Serial.println("CFG OK");
      restartSoon();
    }
  }
}

static void pollSerial() {
  // Longest legal CFG line: every byte of ssid(32) + pass(64) + host(63) percent-encoded = ~560.
  static char line[720];
  static size_t len = 0;
  static bool overflow = false;
  while (Serial.available()) {
    const int c = Serial.read();
    if (c < 0) break;
    if (c == '\r') continue;
    if (c == '\n') {
      if (!overflow) {
        line[len] = 0;
        handleLine(line);
      }
      len = 0;
      overflow = false;
    } else if (len < sizeof(line) - 1) {
      line[len++] = (char)c;
    } else {
      overflow = true;  // too long: ignore the whole line
    }
  }
}

// ------------------------------------------------------------------ loop() services

static bool resolveHub(uint32_t *out) {
  ip4_addr_t a;
  if (ip4addr_aton(g_cfg.host, &a)) {  // host is a literal IP: no DNS needed
    *out = a.addr;
    return a.addr != 0;
  }
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_DGRAM;
  struct addrinfo *res = NULL;
  const int e = lwip_getaddrinfo(g_cfg.host, NULL, &hints, &res);
  if (e != 0 || !res) {
    if (res) lwip_freeaddrinfo(res);
    return false;
  }
  uint32_t ip = 0;
  if (res->ai_family == AF_INET && res->ai_addr)
    ip = ((struct sockaddr_in *)res->ai_addr)->sin_addr.s_addr;
  lwip_freeaddrinfo(res);
  *out = ip;
  return ip != 0;
}

// Resolve after WiFi connects, then every 60 s, or every 10 s while the hub is silent.
static void hubService() {
  static int64_t lastUs = 0;
  static bool done = false;
  if (!g_has_ip) return;
  const int64_t now = esp_timer_get_time();
  const bool force = g_evt_got_ip;
  const bool due = force || !done || now - lastUs >= 60000000 ||
                   (!hubAlive() && now - lastUs >= 10000000);
  if (!due) return;
  if (force) g_evt_got_ip = false;
  uint32_t ip = 0;
  if (resolveHub(&ip)) g_hub_ip = ip;  // on failure keep the last known address
  done = true;
  lastUs = esp_timer_get_time();
  if (force) g_hello_now = true;  // HELLO immediately after WiFi connects
}

static void wifiService(bool assoc, int64_t now, int64_t assocSinceUs) {
  static int64_t lastConnUs = -10000000;
  static int64_t lastKickUs = 0;
  if (!assoc) {
    if (g_need_connect && now - lastConnUs >= 1000000) {
      g_need_connect = false;
      lastConnUs = now;
      if (s_sta_dirty) applyStaConfig();
      esp_wifi_connect();  // result arrives as STA_CONNECTED or STA_DISCONNECTED event
    } else if (!g_need_connect && now - lastConnUs >= 20000000) {
      esp_wifi_disconnect();  // no event for 20 s: abort whatever is pending and try again
      g_need_connect = true;
    }
  } else if (!g_has_ip && now - assocSinceUs >= 20000000 && now - lastKickUs >= 20000000) {
    lastKickUs = now;
    esp_wifi_disconnect();  // associated but DHCP never finished: start over
  }
}

// lock_bssid from the hub: stay on that AP. If it cannot be reached for 30 s the lock is
// suspended for 5 minutes (connect to any AP of the SSID), so a wrong lock cannot cut the
// device off for good.
static void lockService(bool assoc, int64_t now, int64_t unassocSinceUs) {
  static int64_t lockSinceUs = 0;
  static int64_t suspendUntilUs = 0;
  static uint8_t failed[6] = {0};
  uint8_t want[6];
  portENTER_CRITICAL(&g_lockMux);
  memcpy(want, g_lock_want, 6);
  portEXIT_CRITICAL(&g_lockMux);
  const bool wantLock = (want[0] | want[1] | want[2] | want[3] | want[4] | want[5]) != 0;

  if (!wantLock) {
    if (s_lock_active) {
      s_lock_active = false;
      s_sta_dirty = true;  // used at the next reconnect; no need to drop the link now
    }
    suspendUntilUs = 0;
    return;
  }
  const bool suspended = suspendUntilUs != 0 && now < suspendUntilUs && memcmp(want, failed, 6) == 0;
  if (!suspended && (!s_lock_active || memcmp(want, s_lock_bssid, 6) != 0)) {
    memcpy(s_lock_bssid, want, 6);
    s_lock_active = true;
    s_sta_dirty = true;
    lockSinceUs = now;
    suspendUntilUs = 0;
    wifi_ap_record_t ap;
    if (assoc && esp_wifi_sta_get_ap_info(&ap) == ESP_OK && memcmp(ap.bssid, want, 6) != 0)
      esp_wifi_disconnect();  // on another AP: the DISCONNECTED event makes loop() reconnect, locked
  }
  if (s_lock_active && !assoc) {
    const int64_t since = unassocSinceUs > lockSinceUs ? unassocSinceUs : lockSinceUs;
    if (now - since >= 30000000) {
      memcpy(failed, s_lock_bssid, 6);
      suspendUntilUs = now + 300000000;
      s_lock_active = false;
      s_sta_dirty = true;  // applied at the next connect attempt (within 20 s at most)
    }
  }
}

static void printStat() {
  int rssi = 0, ch = 0;
  wifi_ap_record_t ap;
  if (g_assoc && esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
    rssi = ap.rssi;
    ch = ap.primary;
  }
  const uint32_t ip = g_ip;
  const uint8_t *b = (const uint8_t *)&ip;
  Serial.printf("STAT wifi=%d rssi=%d ch=%d ip=%u.%u.%u.%u hub=%d tx=%lu csi=%lu radar=%lu\n",
                g_has_ip ? 1 : 0, rssi, ch, b[0], b[1], b[2], b[3], hubAlive() ? 1 : 0,
                (unsigned long)g_tx_count, (unsigned long)g_csi_sent, (unsigned long)g_radar_frames);
}

// ------------------------------------------------------------------ setup / loop

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  esp_read_mac(g_mac, ESP_MAC_WIFI_STA);
  cfgLoad(g_cfg);
  Serial.println();
  printBanner();
  if (!g_cfg.valid) return;  // not provisioned: WiFi stays off, loop() waits for CFG

  s_csiQ = xQueueCreate(64, sizeof(WsCsiRec));  // 64 x 140 bytes; full queue = counted drop
  if (!s_csiQ) {
    Serial.println("ERR out of memory");
    delay(2000);
    ESP.restart();
  }

  if (g_cfg.kind & WS_KIND_RADAR) {
    Serial2.setRxBufferSize(1024);
    Serial2.begin(256000, SERIAL_8N1, RADAR_RX_PIN, RADAR_TX_PIN);
  }

  esp_err_t bwErr = ESP_OK, psErr = ESP_OK;
  const esp_err_t wifiErr = wifiStart(&bwErr, &psErr);
  MeshInit mi;
  memset(&mi, 0, sizeof(mi));
  if (wifiErr == ESP_OK && (g_cfg.kind & WS_KIND_NODE)) meshStart(mi);
  // 0x0 everywhere = all good. Anything else is an esp_err_t from that step.
  Serial.printf("INIT wifi=0x%x bw=0x%x ps=0x%x now=0x%x peer=0x%x rate=0x%x csi=0x%x\n",
                (unsigned)wifiErr, (unsigned)bwErr, (unsigned)psErr, (unsigned)mi.now,
                (unsigned)mi.peer, (unsigned)mi.rate, (unsigned)mi.csi);
  if (wifiErr != ESP_OK) {
    Serial.println("ERR wifi start failed, restarting in 5 s");
    delay(5000);
    ESP.restart();
  }

  static esp_timer_handle_t ledTimer;
  esp_timer_create_args_t ta;
  memset(&ta, 0, sizeof(ta));
  ta.callback = ledTick;
  ta.name = "led";
  if (esp_timer_create(&ta, &ledTimer) == ESP_OK) esp_timer_start_periodic(ledTimer, 50000);

  xTaskCreatePinnedToCore(netTask, "ws_net", 6144, NULL, 6, NULL, 1);
  if (g_cfg.kind & WS_KIND_NODE) xTaskCreatePinnedToCore(txTask, "ws_tx", 3072, NULL, 10, NULL, 1);
}

void loop() {
  pollSerial();
  const int64_t now = esp_timer_get_time();

  if (!g_cfg.valid) {  // waiting for provisioning
    static int64_t lastBanner = 0;
    if (now - lastBanner >= 3000000) {
      lastBanner = now;
      printBanner();
    }
    delay(10);
    return;
  }

  if (g_reboot_req) {
    Serial.println("REBOOT requested by hub");
    restartSoon();
  }

  // One snapshot of "associated" per pass, with the time of the last change.
  static bool prevAssoc = false;
  static int64_t assocSinceUs = 0, unassocSinceUs = 0;
  const bool assoc = g_assoc;
  if (assoc != prevAssoc) {
    prevAssoc = assoc;
    if (assoc) {
      assocSinceUs = now;
      if (g_now_ready) nowSetRate();  // cheap, and makes sure the rate survives a reconnect
    } else {
      unassocSinceUs = now;
    }
  }
  wifiService(assoc, now, assocSinceUs);
  lockService(assoc, now, unassocSinceUs);
  hubService();

  static bool prevWifi = false, prevHub = false;
  static int64_t lastStat = 0;
  const bool wifi = g_has_ip, hub = hubAlive();
  const bool periodic = now - lastStat >= 5000000;
  if (periodic || wifi != prevWifi || hub != prevHub) {  // every 5 s, and at once on a change
    prevWifi = wifi;
    prevHub = hub;
    printStat();
    if (periodic) lastStat = now;
  }
  delay(5);
}
