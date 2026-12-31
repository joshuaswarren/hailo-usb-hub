#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "ns_fast_proto.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>

/* Minimal exact libusb-1.0 LP64 ABI declarations (links directly to libusb-1.0.so.0) */
typedef struct libusb_context libusb_context;
typedef struct libusb_device libusb_device;
typedef struct libusb_device_handle libusb_device_handle;
struct libusb_transfer;
typedef void (*libusb_transfer_cb_fn)(struct libusb_transfer *transfer);

struct libusb_version {
    const uint16_t major;
    const uint16_t minor;
    const uint16_t micro;
    const uint16_t nano;
    const char *rc;
    const char *describe;
};

struct libusb_device_descriptor {
    uint8_t  bLength;
    uint8_t  bDescriptorType;
    uint16_t bcdUSB;
    uint8_t  bDeviceClass;
    uint8_t  bDeviceSubClass;
    uint8_t  bDeviceProtocol;
    uint8_t  bMaxPacketSize0;
    uint16_t idVendor;
    uint16_t idProduct;
    uint16_t bcdDevice;
    uint8_t  iManufacturer;
    uint8_t  iProduct;
    uint8_t  iSerialNumber;
    uint8_t  bNumConfigurations;
};

struct libusb_endpoint_descriptor {
    uint8_t  bLength;
    uint8_t  bDescriptorType;
    uint8_t  bEndpointAddress;
    uint8_t  bmAttributes;
    uint16_t wMaxPacketSize;
    uint8_t  bInterval;
    uint8_t  bRefresh;
    uint8_t  bSynchAddress;
    const unsigned char *extra;
    int extra_length;
};

struct libusb_interface_descriptor {
    uint8_t  bLength;
    uint8_t  bDescriptorType;
    uint8_t  bInterfaceNumber;
    uint8_t  bAlternateSetting;
    uint8_t  bNumEndpoints;
    uint8_t  bInterfaceClass;
    uint8_t  bInterfaceSubClass;
    uint8_t  bInterfaceProtocol;
    uint8_t  iInterface;
    const struct libusb_endpoint_descriptor *endpoint;
    const unsigned char *extra;
    int extra_length;
};

struct libusb_interface {
    const struct libusb_interface_descriptor *altsetting;
    int num_altsetting;
};

struct libusb_config_descriptor {
    uint8_t  bLength;
    uint8_t  bDescriptorType;
    uint16_t wTotalLength;
    uint8_t  bNumInterfaces;
    uint8_t  bConfigurationValue;
    uint8_t  iConfiguration;
    uint8_t  bmAttributes;
    uint8_t  MaxPower;
    const struct libusb_interface *interface;
    const unsigned char *extra;
    int extra_length;
};

struct libusb_iso_packet_descriptor {
    unsigned int length;
    unsigned int actual_length;
    int status;
};

struct libusb_transfer {
    libusb_device_handle *dev_handle;
    uint8_t flags;
    unsigned char endpoint;
    unsigned char type;
    unsigned int timeout;
    int status;
    int length;
    int actual_length;
    libusb_transfer_cb_fn callback;
    void *user_data;
    unsigned char *buffer;
    int num_iso_packets;
    struct libusb_iso_packet_descriptor iso_packet_desc[];
};

#define LIBUSB_TRANSFER_TYPE_BULK 2
#define LIBUSB_TRANSFER_COMPLETED 0

_Static_assert(sizeof(struct libusb_transfer) == 64, "LP64 libusb_transfer size");
_Static_assert(offsetof(struct libusb_transfer, endpoint) == 9, "endpoint offset");
_Static_assert(offsetof(struct libusb_transfer, type) == 10, "type offset");
_Static_assert(offsetof(struct libusb_transfer, timeout) == 12, "timeout offset");
_Static_assert(offsetof(struct libusb_transfer, length) == 20, "length offset");
_Static_assert(offsetof(struct libusb_transfer, callback) == 32, "callback offset");
_Static_assert(offsetof(struct libusb_transfer, buffer) == 48, "buffer offset");

extern const struct libusb_version *libusb_get_version(void);
extern int libusb_init(libusb_context **ctx);
extern void libusb_exit(libusb_context *ctx);
extern ssize_t libusb_get_device_list(libusb_context *ctx, libusb_device ***list);
extern void libusb_free_device_list(libusb_device **list, int unref_devices);
extern int libusb_get_device_descriptor(libusb_device *dev, struct libusb_device_descriptor *desc);
extern int libusb_get_active_config_descriptor(libusb_device *dev, struct libusb_config_descriptor **config);
extern void libusb_free_config_descriptor(struct libusb_config_descriptor *config);
extern int libusb_open(libusb_device *dev, libusb_device_handle **dev_handle);
extern void libusb_close(libusb_device_handle *dev_handle);
extern int libusb_claim_interface(libusb_device_handle *dev_handle, int interface_number);
extern int libusb_release_interface(libusb_device_handle *dev_handle, int interface_number);
extern struct libusb_transfer *libusb_alloc_transfer(int iso_packets);
extern void libusb_free_transfer(struct libusb_transfer *transfer);
extern int libusb_submit_transfer(struct libusb_transfer *transfer);
extern int libusb_handle_events_timeout_completed(libusb_context *ctx, struct timeval *tv, int *completed);
extern const char *libusb_error_name(int errcode);

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

struct xfer_state {
    int done;
    int status;
    int actual_length;
};

static void on_xfer_done(struct libusb_transfer *t) {
    struct xfer_state *st = (struct xfer_state *)t->user_data;
    st->status = t->status;
    st->actual_length = t->actual_length;
    st->done = 1;
}

static int async_bulk_rpc(libusb_context *ctx, libusb_device_handle *h,
                          uint8_t ep_out, uint8_t ep_in,
                          uint8_t *tx_buf, int tx_len,
                          uint8_t *rx_buf, int rx_cap, int *rx_len_out,
                          unsigned int timeout_ms) {
    struct libusb_transfer *t_in = libusb_alloc_transfer(0);
    struct libusb_transfer *t_out = libusb_alloc_transfer(0);
    if (!t_in || !t_out) {
        if (t_in) libusb_free_transfer(t_in);
        if (t_out) libusb_free_transfer(t_out);
        return -ENOMEM;
    }

    struct xfer_state st_in = {0, 0, 0};
    struct xfer_state st_out = {0, 0, 0};

    /* Pre-arm IN transfer BEFORE submitting OUT to eliminate host wakeup gap */
    t_in->dev_handle = h;
    t_in->endpoint = ep_in;
    t_in->type = LIBUSB_TRANSFER_TYPE_BULK;
    t_in->timeout = timeout_ms;
    t_in->buffer = rx_buf;
    t_in->length = rx_cap;
    t_in->callback = on_xfer_done;
    t_in->user_data = &st_in;

    t_out->dev_handle = h;
    t_out->endpoint = ep_out;
    t_out->type = LIBUSB_TRANSFER_TYPE_BULK;
    t_out->timeout = timeout_ms;
    t_out->buffer = tx_buf;
    t_out->length = tx_len;
    t_out->callback = on_xfer_done;
    t_out->user_data = &st_out;

    int rc = libusb_submit_transfer(t_in);
    if (rc == 0) rc = libusb_submit_transfer(t_out);
    if (rc != 0) {
        libusb_free_transfer(t_in);
        libusb_free_transfer(t_out);
        return rc;
    }

    while (!st_in.done || !st_out.done) {
        struct timeval tv = { .tv_sec = 1, .tv_usec = 0 };
        rc = libusb_handle_events_timeout_completed(ctx, &tv, NULL);
        if (rc < 0) break;
    }

    int err = 0;
    if (st_out.status != LIBUSB_TRANSFER_COMPLETED) err = -EIO;
    else if (st_in.status != LIBUSB_TRANSFER_COMPLETED) err = -EIO;
    if (rx_len_out) *rx_len_out = st_in.actual_length;

    libusb_free_transfer(t_in);
    libusb_free_transfer(t_out);
    return err;
}

static int find_ns_fast_device(libusb_context *ctx, libusb_device **dev_out,
                               int *if_num_out, uint8_t *ep_out_out, uint8_t *ep_in_out,
                               int *num_ifaces_out) {
    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(ctx, &list);
    if (cnt < 0) return (int)cnt;

    int found = 0;
    for (ssize_t i = 0; i < cnt; ++i) {
        struct libusb_device_descriptor dd;
        if (libusb_get_device_descriptor(list[i], &dd) != 0) continue;
        if (dd.idVendor != NS_FAST_USB_VID || dd.idProduct != NS_FAST_USB_PID) continue;

        struct libusb_config_descriptor *cfg = NULL;
        if (libusb_get_active_config_descriptor(list[i], &cfg) != 0) continue;
        if (num_ifaces_out) *num_ifaces_out = cfg->bNumInterfaces;

        for (int j = 0; j < cfg->bNumInterfaces; ++j) {
            const struct libusb_interface_descriptor *id = &cfg->interface[j].altsetting[0];
            if (id->bInterfaceClass == NS_FAST_IFACE_CLASS &&
                id->bInterfaceSubClass == NS_FAST_IFACE_SUBCLASS &&
                id->bInterfaceProtocol == NS_FAST_IFACE_PROTOCOL &&
                id->bNumEndpoints >= 2) {
                uint8_t eo = 0, ei = 0;
                for (int k = 0; k < id->bNumEndpoints; ++k) {
                    uint8_t addr = id->endpoint[k].bEndpointAddress;
                    if (addr & 0x80) ei = addr;
                    else eo = addr;
                }
                if (eo && ei) {
                    *if_num_out = id->bInterfaceNumber;
                    *ep_out_out = eo;
                    *ep_in_out = ei;
                    if (dev_out) *dev_out = list[i];
                    found = 1;
                    break;
                }
            }
        }
        libusb_free_config_descriptor(cfg);
        if (found) break;
    }
    if (!found) libusb_free_device_list(list, 1);
    return found ? 1 : 0;
}

int main(int argc, char **argv) {
    libusb_context *ctx = NULL;
    int rc = libusb_init(&ctx);
    if (rc != 0) {
        fprintf(stderr, "libusb_init failed: %s\n", libusb_error_name(rc));
        return 1;
    }

    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        const struct libusb_version *v = libusb_get_version();
        int if_num = -1, num_ifaces = 0;
        uint8_t ep_out = 0, ep_in = 0;
        int found = find_ns_fast_device(ctx, NULL, &if_num, &ep_out, &ep_in, &num_ifaces);
        printf("ns_fast_host self-test OK: libusb=%u.%u.%u.%u transfer_sz=%zu proto_hdr=%zu dongle_ifaces=%d ns_fast_iface_present=%d\n",
               v->major, v->minor, v->micro, v->nano,
               sizeof(struct libusb_transfer), sizeof(struct ns_fast_hdr),
               num_ifaces, found);
        libusb_exit(ctx);
        return 0;
    }

    int if_num = -1, num_ifaces = 0;
    uint8_t ep_out = 0, ep_in = 0;
    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(ctx, &list);
    libusb_device *target = NULL;
    for (ssize_t i = 0; i < cnt; ++i) {
        struct libusb_device_descriptor dd;
        if (libusb_get_device_descriptor(list[i], &dd) != 0) continue;
        if (dd.idVendor != NS_FAST_USB_VID || dd.idProduct != NS_FAST_USB_PID) continue;
        struct libusb_config_descriptor *cfg = NULL;
        if (libusb_get_active_config_descriptor(list[i], &cfg) != 0) continue;
        num_ifaces = cfg->bNumInterfaces;
        for (int j = 0; j < cfg->bNumInterfaces; ++j) {
            const struct libusb_interface_descriptor *id = &cfg->interface[j].altsetting[0];
            if (id->bInterfaceClass == NS_FAST_IFACE_CLASS &&
                id->bInterfaceSubClass == NS_FAST_IFACE_SUBCLASS &&
                id->bInterfaceProtocol == NS_FAST_IFACE_PROTOCOL) {
                for (int k = 0; k < id->bNumEndpoints; ++k) {
                    uint8_t addr = id->endpoint[k].bEndpointAddress;
                    if (addr & 0x80) ep_in = addr; else ep_out = addr;
                }
                if_num = id->bInterfaceNumber;
                target = list[i];
                break;
            }
        }
        libusb_free_config_descriptor(cfg);
        if (target) break;
    }

    if (!target) {
        fprintf(stderr, "ns_fast Interface 5 (subclass 0x4E) not found on 0b05:1d6f (active interfaces=%d)\n", num_ifaces);
        libusb_free_device_list(list, 1);
        libusb_exit(ctx);
        return 2;
    }

    libusb_device_handle *h = NULL;
    rc = libusb_open(target, &h);
    libusb_free_device_list(list, 1);
    if (rc != 0) {
        fprintf(stderr, "libusb_open failed: %s\n", libusb_error_name(rc));
        libusb_exit(ctx);
        return 3;
    }
    rc = libusb_claim_interface(h, if_num);
    if (rc != 0) {
        fprintf(stderr, "libusb_claim_interface(%d) failed: %s\n", if_num, libusb_error_name(rc));
        libusb_close(h);
        libusb_exit(ctx);
        return 4;
    }

    if (argc >= 3 && strcmp(argv[1], "--hef") == 0) {
        int iters = (argc >= 4) ? atoi(argv[3]) : 256;
        FILE *f = fopen(argv[2], "rb");
        if (!f) { perror("fopen hef"); return 5; }
        fseek(f, 0, SEEK_END);
        long hsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (hsz <= 0 || (uint64_t)hsz > NS_FAST_MAX_PAYLOAD) { fclose(f); return 5; }
        uint8_t *load_tx = malloc(sizeof(struct ns_fast_hdr) + (size_t)hsz);
        uint8_t load_rx[64];
        struct ns_fast_hdr lhdr = { NS_FAST_MAGIC, NS_OP_LOAD_HEF, 0, 1, (uint32_t)hsz };
        memcpy(load_tx, &lhdr, sizeof(lhdr));
        if (fread(load_tx + sizeof(lhdr), 1, (size_t)hsz, f) != (size_t)hsz) { fclose(f); free(load_tx); return 5; }
        fclose(f);
        int rx_len = 0;
        rc = async_bulk_rpc(ctx, h, ep_out, ep_in, load_tx, (int)(sizeof(lhdr) + (size_t)hsz), load_rx, sizeof(load_rx), &rx_len, 15000);
        free(load_tx);
        struct ns_fast_hdr lrep;
        struct ns_fast_model_info minfo;
        if (rc != 0 || rx_len < (int)(sizeof(lrep) + sizeof(minfo))) {
            fprintf(stderr, "LOAD_HEF failed: rc=%d rx_len=%d\n", rc, rx_len);
            return 6;
        }
        memcpy(&lrep, load_rx, sizeof(lrep));
        memcpy(&minfo, load_rx + sizeof(lrep), sizeof(minfo));
        if (lrep.status != 0) { fprintf(stderr, "LOAD_HEF status=%u\n", lrep.status); return 6; }
        uint8_t *tx = calloc(1, sizeof(struct ns_fast_hdr) + minfo.in_bytes);
        uint8_t *rx = calloc(1, sizeof(struct ns_fast_hdr) + minfo.out_bytes + 1024);
        double *lats = calloc((size_t)iters, sizeof(double));
        for (int i = -16; i < iters; ++i) {
            struct ns_fast_hdr ihdr = { NS_FAST_MAGIC, NS_OP_INFER, 0, (uint32_t)(i + 16), minfo.in_bytes };
            memcpy(tx, &ihdr, sizeof(ihdr));
            double t0 = now_us();
            rc = async_bulk_rpc(ctx, h, ep_out, ep_in, tx, (int)(sizeof(ihdr) + minfo.in_bytes),
                                rx, (int)(sizeof(ihdr) + minfo.out_bytes + 1024), &rx_len, 2000);
            double t1 = now_us();
            if (rc != 0 || rx_len < (int)(sizeof(ihdr) + minfo.out_bytes)) { fprintf(stderr, "INFER fail\n"); break; }
            if (i >= 0) lats[i] = t1 - t0;
        }
        qsort(lats, (size_t)iters, sizeof(double), cmp_double);
        double sum = 0.0;
        for (int i = 0; i < iters; ++i) sum += lats[i];
        printf("ns_fast INFER hef=%s in=%uB out=%uB iters=%d p50=%.1fus p95=%.1fus p99=%.1fus mean=%.1fus fps=%.1f\n",
               argv[2], minfo.in_bytes, minfo.out_bytes, iters,
               lats[(size_t)(0.50 * (iters - 1))], lats[(size_t)(0.95 * (iters - 1))],
               lats[(size_t)(0.99 * (iters - 1))], sum / iters, 1e6 / (sum / iters));
        free(tx); free(rx); free(lats);
        libusb_release_interface(h, if_num);
        libusb_close(h);
        libusb_exit(ctx);
        return 0;
    }

    int payload_bytes = (argc >= 3 && strcmp(argv[1], "--ping") == 0) ? atoi(argv[2]) : 1024;
    int iters = (argc >= 4) ? atoi(argv[3]) : 256;
    size_t msg_len = sizeof(struct ns_fast_hdr) + (size_t)payload_bytes;
    uint8_t *tx = calloc(1, msg_len);
    uint8_t *rx = calloc(1, msg_len + 1024);
    double *lats = calloc((size_t)iters, sizeof(double));

    for (int i = -16; i < iters; ++i) {
        struct ns_fast_hdr hdr = { NS_FAST_MAGIC, NS_OP_PING, 0, (uint32_t)(i + 16), (uint32_t)payload_bytes };
        memcpy(tx, &hdr, sizeof(hdr));
        int rx_len = 0;
        double t0 = now_us();
        rc = async_bulk_rpc(ctx, h, ep_out, ep_in, tx, (int)msg_len, rx, (int)(msg_len + 1024), &rx_len, 2000);
        double t1 = now_us();
        if (rc != 0 || rx_len < (int)sizeof(struct ns_fast_hdr)) {
            fprintf(stderr, "ping iter %d failed: rc=%d rx_len=%d\n", i, rc, rx_len);
            break;
        }
        if (i >= 0) lats[i] = t1 - t0;
    }

    qsort(lats, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) sum += lats[i];
    printf("ns_fast PING if=%d ep_out=0x%02x ep_in=0x%02x payload=%dB iters=%d p50=%.1fus p95=%.1fus p99=%.1fus mean=%.1fus\n",
           if_num, ep_out, ep_in, payload_bytes, iters,
           lats[(size_t)(0.50 * (iters - 1))],
           lats[(size_t)(0.95 * (iters - 1))],
           lats[(size_t)(0.99 * (iters - 1))],
           sum / iters);

    free(tx);
    free(rx);
    free(lats);
    libusb_release_interface(h, if_num);
    libusb_close(h);
    libusb_exit(ctx);
    return 0;
}
