// Wire formats (docs/how-it-works.md, appendix A2 to A4). All integers little-endian, structs packed.
// The ESP32 is little-endian, so these structs are the bytes on the wire.
#pragma once
#include <stdint.h>

#define WS_PROTO_VER 1
#define WS_FW_VER 4

#define WS_KIND_NODE 0x01   // mesh CSI node
#define WS_KIND_RADAR 0x02  // LD2450 on UART2

#define WS_T_HELLO 1
#define WS_T_CSI 2
#define WS_T_RADAR 3
#define WS_T_CONFIG 0x81

#define WS_MAX_DGRAM 1400
#define WS_CSI_LEN 128  // LLTF only: 64 subcarriers x (imag int8, real int8)
#define WS_DEFAULT_RATE_HZ 50
#define WS_DEFAULT_PORT 47800

// Section 2: ESP-NOW broadcast payload (12 bytes).
struct __attribute__((packed)) WsSense {
  uint8_t magic[2];  // 'W' 'S'
  uint8_t ver;       // 1
  uint8_t dev_id;
  uint32_t seq;
  uint32_t reserved;  // 0
};

// Section 3: uplink header (24 bytes).
struct __attribute__((packed)) WsHdr {
  uint8_t magic[2];  // 'W' 'S'
  uint8_t ver;       // 1
  uint8_t type;
  uint8_t dev_id;
  uint8_t kind;
  uint16_t count;
  uint8_t token[8];
  uint64_t now_us;
};

// type 1 HELLO body (42 bytes).
struct __attribute__((packed)) WsHello {
  uint8_t mac[6];
  uint8_t bssid[6];
  uint16_t fw_ver;
  uint32_t uptime_s;
  int8_t wifi_rssi;
  uint8_t channel;
  uint8_t rate_hz;
  uint8_t flags;  // bit0 CSI reporting on, bit1 radar frames seen in the last 2 s
  uint32_t free_heap;
  uint32_t tx_count;
  uint32_t csi_count;
  uint32_t radar_frames;
  uint32_t ip;  // bytes on the wire are a, b, c, d of a.b.c.d
};

// type 2 CSI record (12 bytes + csi_len; this firmware only sends csi_len = 128).
struct __attribute__((packed)) WsCsiRec {
  uint8_t tx_id;
  int8_t rssi;
  int8_t noise;
  uint8_t csi_len;
  uint32_t seq;
  uint32_t rx_us;
  int8_t csi[WS_CSI_LEN];
};

// type 3 RADAR record (30 bytes).
struct __attribute__((packed)) WsRadarTarget {
  int16_t x_mm;
  int16_t y_mm;
  int16_t v_cms;
  uint16_t res_mm;
};
struct __attribute__((packed)) WsRadarRec {
  uint32_t t_us;
  uint8_t n;
  uint8_t pad;
  WsRadarTarget t[3];
};

// Section 4: downlink CONFIG = 16-byte header + 12-byte body.
struct __attribute__((packed)) WsCfgHdr {
  uint8_t magic[2];
  uint8_t ver;
  uint8_t type;  // 0x81
  uint8_t dev_id;
  uint8_t kind;
  uint16_t count;
  uint8_t token[8];
};
struct __attribute__((packed)) WsCfgBody {
  uint8_t rate_hz;
  uint8_t csi_on;
  uint8_t identify_s;
  uint8_t reboot;
  uint8_t lock_bssid[6];
  uint16_t cfg_seq;
};

static_assert(sizeof(WsSense) == 12, "sensing payload must be 12 bytes");
static_assert(sizeof(WsHdr) == 24, "uplink header must be 24 bytes");
static_assert(sizeof(WsHello) == 42, "HELLO body must be 42 bytes");
static_assert(sizeof(WsCsiRec) == 12 + WS_CSI_LEN, "CSI record must be 12 + 128 bytes");
static_assert(sizeof(WsRadarRec) == 30, "RADAR record must be 30 bytes");
static_assert(sizeof(WsCfgHdr) == 16, "CONFIG header must be 16 bytes");
static_assert(sizeof(WsCfgBody) == 12, "CONFIG body must be 12 bytes");
