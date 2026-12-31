#ifndef NS_FAST_PROTO_H
#define NS_FAST_PROTO_H

#include <stdint.h>

#define NS_FAST_USB_VID          0x0B05u
#define NS_FAST_USB_PID          0x1D6Fu
#define NS_FAST_IFACE_CLASS      0xFFu
#define NS_FAST_IFACE_SUBCLASS   0x4Eu
#define NS_FAST_IFACE_PROTOCOL   0x01u
#define NS_FAST_IFACE_INDEX      5

#define NS_FAST_MAGIC            0x4E534631u /* "NSF1" */
#define NS_FAST_MAX_PAYLOAD      (64u * 1024u * 1024u)

enum ns_fast_op {
    NS_OP_PING     = 0x01,
    NS_OP_LOAD_HEF = 0x02,
    NS_OP_INFER    = 0x03,
    NS_OP_UNLOAD   = 0x04,
    NS_OP_REBOOT   = 0xFE
};

struct __attribute__((packed)) ns_fast_hdr {
    uint32_t magic;
    uint16_t op;
    uint16_t status;      /* 0 = OK, non-zero = hailo_status or errno */
    uint32_t seq;
    uint32_t payload_len;
};

struct __attribute__((packed)) ns_fast_model_info {
    uint32_t in_bytes;
    uint32_t out_bytes;
    uint32_t num_inputs;
    uint32_t num_outputs;
};

_Static_assert(sizeof(struct ns_fast_hdr) == 16, "ns_fast_hdr must be 16 bytes");
_Static_assert(sizeof(struct ns_fast_model_info) == 16, "ns_fast_model_info must be 16 bytes");

#endif /* NS_FAST_PROTO_H */
